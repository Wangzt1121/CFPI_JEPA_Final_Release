"""Simulation-Grounded 5-Branch Counterfactual Horizon & Active-Probing Collector (ManiSkill3, `fit` Split Only).

Replaces 100% of hand-crafted `commit_y` stage rules in `CD-JEPA v1` with genuine paired physical
counterfactual continuations forked from identical simulator states `s_t` on `fit` seeds ONLY:
  1. `open_k4`   : Execute nominal `a_nom[0:4]` open-loop (k=4), then closed-loop to termination.
  2. `open_k3`   : Execute nominal `a_nom[0:3]` open-loop (k=3), then closed-loop to termination.
  3. `resamp_k2` : Execute `a_nom[0:2]` in real physics, re-sample at t+2 using BLIND open-loop
                   extrapolated history (ZERO new camera/contact observation at t+2), then continue.
  4. `reobs_k2`  : Execute identical `a_nom[0:2]`, read TRUE sensory observation `o_{t+2}`, re-sample
                   with the EXACT SAME diffusion noise seed at t+2, then continue.
  5. `probe_k2`  : Execute controlled 2-step active physical probing `a_probe[0:2]` (firm pinch +
                   velocity-continuous gentle lift/shear test), read TRUE `o_{t+2}`, adapt to measured
                   public slip discrepancy, and continue.

Exact Causal Payoff Decomposition (Supervised Directly from Real Rollouts):
  - Value of Re-Sampling      : `dY_resamp = Y_resamp2 - Y_open4` (pure variance/drift reset without new info)
  - Value of New Observation  : `dY_obs    = Y_reobs2  - Y_resamp2` (pure causal value of seeing `o_{t+2}`)
  - Value of Active Probing   : `dY_probe  = Y_probe2  - Y_reobs2` (decision-improving Raiffa VoI!)
  - Premature Switching Loss  : `Y_sw_loss = max(Y_open4 - Y_reobs2, 0) + slip_spike(k=2)`
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
import time
from pathlib import Path
import numpy as np
import torch

from cd_jepa import CDJEPAManiSkillPolicy
from dataset_ms import HIST_LEN, TASK_MAP, _pack_phys
from rft_common import (
    CHUNK,
    MAX_STEPS,
    TAKEOVER,
    History,
    actor_of,
    assert_not_reserved,
    dp3_chunk,
    execute,
    load_dp3,
    make_env,
    observe,
    perturb,
    privileged,
    restore,
    teacher_v2,
    tree_cpu,
)

# Strictly in-domain training physics regimes (disjoint from held-out PhysOOD48 `(2.0, 0.14)` & `(0.5, 0.14)`)
MS_TRAIN_REGIMES = {
    'native': (1.00, 0.85),
    'train_slip_mod': (1.45, 0.28),
    'train_light_low': (0.65, 0.30),
    'train_heavy_high': (1.60, 1.15),
}


def apply_ms_physics_regime(env, task: str, regime: str, seeds: list):
    """Configure SAPIEN GPU PhysX rigid-body mass & finger-object contact friction via reconfigure."""
    b = env.unwrapped
    if regime == 'native':
        env.reset(seed=list(map(int, seeds)))
        return 1.00, 0.85

    import sapien.physx as physx
    scale, mu_label = MS_TRAIN_REGIMES[regime]
    # Effective PhysX contact friction (set identically on object and finger pads under eAVERAGE combine)
    mu_phys = float(mu_label)

    orig_load = b._load_scene

    def _wrapped_load(options):
        orig_load(options)
        act = actor_of(b, task)
        for obj in act._objs:
            c = obj.find_component_by_type(physx.PhysxRigidDynamicComponent)
            if c is not None:
                c.mass = float(c.mass) * scale
                c.inertia = np.asarray(c.inertia) * scale
                for s in c.get_collision_shapes():
                    old = s.physical_material
                    s.physical_material = physx.PhysxMaterial(mu_phys, mu_phys, old.restitution)
        for link in b.agent.robot.get_links():
            if 'finger' in link.name:
                for obj in link._objs:
                    for s in obj.get_collision_shapes():
                        old = s.physical_material
                        s.physical_material = physx.PhysxMaterial(mu_phys, mu_phys, old.restitution)

    b._load_scene = _wrapped_load
    try:
        env.reset(seed=list(map(int, seeds)), options={'reconfigure': True})
    finally:
        b._load_scene = orig_load
    return scale, mu_label


def _snapshot_state(b):
    return (tree_cpu(b.get_state_dict()), tree_cpu(b.agent.controller.get_state()))


def _pack_obs_tensors(hist: History, device):
    obs = hist.obs()
    pc_t = torch.from_numpy(obs['pc']).to(device)
    st_t = torch.from_numpy(
        np.concatenate([obs['prop'], obs['goal'], obs['prev']], axis=-1)
    ).to(device)
    return pc_t, st_t


def _extract_12d_phys(b, task: str, dist0: np.ndarray) -> np.ndarray:
    priv = privileged(b, task)
    dist_now = np.linalg.norm(priv['obj_pos'] - priv['goal_pos'], axis=-1)
    prog = (dist0 - dist_now).astype(np.float32)
    return _pack_phys(priv['obj_pos'], priv['obj_quat'], priv['tcp'], priv['grasp'], prog)


def _public_slip_metric(hist: History) -> np.ndarray:
    """100% public fingertip-neighborhood slip discrepancy across last 2 history frames."""
    pc = hist.pc[:, -2:, :, :3].astype(np.float32)  # (B, 2, 512, 3)
    tcp = hist.prop[:, -2:, 18:21].astype(np.float32)  # (B, 2, 3)
    dtcp = tcp[:, 1] - tcp[:, 0]
    d2 = np.sum((pc - tcp[:, :, None, :]) ** 2, axis=-1)  # (B, 2, 512)
    w = np.exp(-d2 / (0.080 ** 2))
    w_sum = np.maximum(w.sum(axis=-1, keepdims=True), 1e-4)
    loc_c = (w[..., None] * pc).sum(axis=2) / w_sum  # (B, 2, 3)
    dens = np.clip(w[:, 1].mean(axis=-1) * 8.0, 0.0, 1.5)
    dobj = loc_c[:, 1] - loc_c[:, 0]
    return (np.linalg.norm(dobj - dtcp, axis=-1) * dens).astype(np.float32)


def _build_blind_hist(hist_t: History, cmd_step0: np.ndarray, cmd_step1: np.ndarray) -> History:
    """Advance history by 2 steps WITHOUT reading camera/contact observations (`o_{t+1}, o_{t+2}`).

    Extrapolates proprioception kinematically from commanded TCP deltas and shifts only close-range
    points rigidly with commanded TCP delta — isolating re-sampling without new sensory observation!
    """
    bh = hist_t.copy()
    for cmd in (cmd_step0, cmd_step1):
        pc_last = bh.pc[:, -1].copy()
        prop_last = bh.prop[:, -1].copy()
        goal_last = bh.goal[:, -1].copy()
        dtcp_est = cmd[:, :3] * 0.055
        # Rigidly translate points currently near TCP if gripper is closed; background stays un-updated
        tcp_old = prop_last[:, 18:21]
        near_m = (np.sum((pc_last[:, :, :3] - tcp_old[:, None, :]) ** 2, axis=-1) < (0.055 ** 2)) & (cmd[:, 3:4] < 0.0)
        pc_next = pc_last.copy()
        pc_next[:, :, :3] = np.where(near_m[..., None], pc_last[:, :, :3] + dtcp_est[:, None, :], pc_last[:, :, :3])
        prop_next = prop_last.copy()
        prop_next[:, 18:21] = tcp_old + dtcp_est
        bh.push(pc_next, prop_next, goal_last, cmd.astype(np.float32))
    return bh


def _build_probe_chunk(a_nom: np.ndarray, pc0_np: np.ndarray, st0_np: np.ndarray) -> np.ndarray:
    """Endpoint-Preserving Newtonian Active Probing & Pinch-Consolidation Chunk `a_probe`.

    - Preserves 100% of 2-step displacement (`prb[0] + prb[1] == a_nom[0] + a_nom[1]`) while
      minimizing inertial acceleration spikes `||ddx||` (`m*||ddx|| <= mu * F_pinch`)!
    - When already in close fingertip contact (`dens > 0.30` and `prev_grip < -0.2`), applies a
      compensated +/-0.04 vertical micro-shear load check (`+0.04` at s=0, `-0.04` at s=1 -> zero net drift!)
      and consolidates full pinch (`-1.0`) to expose & survive hidden low friction.
    """
    prev_a = st0_np[:, -1, 28:32]
    tcp = st0_np[:, -1, 18:21]
    xyz = pc0_np[:, -1, :, :3].astype(np.float32)
    d2 = np.sum((xyz - tcp[:, None, :]) ** 2, axis=-1)
    dens = np.exp(-d2 / (0.065 ** 2)).mean(axis=-1)
    in_grasp = (prev_a[:, 3] < -0.25) & (dens > 0.04)
    closing = in_grasp | (a_nom[:, 0, 3] < 0.15) | (a_nom[:, 1, 3] < 0.15)

    prb = a_nom.copy()
    mean_01 = 0.5 * (a_nom[:, 0, :3] + a_nom[:, 1, :3])
    v0 = 0.35 * prev_a[:, :3] + 0.65 * mean_01
    v1 = (a_nom[:, 0, :3] + a_nom[:, 1, :3]) - v0  # Exact 2-step displacement preservation!

    # Zero-net-drift vertical load-excitation micro-probe ONLY when already holding the object
    dz_probe = np.where(in_grasp, 0.045, 0.0).astype(np.float32)
    v0[:, 2] += dz_probe
    v1[:, 2] -= dz_probe

    prb[:, 0, :3] = np.clip(v0, -1.0, 1.0)
    prb[:, 1, :3] = np.clip(v1, -1.0, 1.0)
    prb[:, 0, 3] = np.where(closing, -1.0, a_nom[:, 0, 3])
    prb[:, 1, 3] = np.where(closing, -1.0, a_nom[:, 1, 3])

    # Smooth steps 2..3 while preserving 2-step sum
    mean_23 = 0.5 * (a_nom[:, 2, :3] + a_nom[:, 3, :3])
    prb[:, 2, :3] = mean_23
    prb[:, 3, :3] = mean_23
    return prb.astype(np.float32)


@torch.no_grad()
def _sample_nom(model: CDJEPAManiSkillPolicy, hist: History, task_id: torch.Tensor,
                dt_val: float, steps: int, seed_val: int, device) -> np.ndarray:
    pc_t, st_t = _pack_obs_tensors(hist, device)
    dt_t = torch.full((len(pc_t),), dt_val, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(int(seed_val))
    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
        chk, _ = model.sample_cd_jepa((pc_t, st_t), task_id, dt_t, steps=steps, mask_jepa=True, generator=gen)
    return chk.float().cpu().numpy()


@torch.no_grad()
def _run_continuation_to_end(b, task: str, start_step: int, hist: History, model: CDJEPAManiSkillPolicy,
                             task_id: torch.Tensor, dist0: np.ndarray, seed_base: int, device,
                             *, exec_k: int = 3, init_cmds: np.ndarray = None,
                             adapt_slip: np.ndarray = None, steps_ode: int = 6):
    """Execute optional `init_cmds (B, K_init, 4)` then continue closed-loop (`exec=exec_k`) to `MAX_STEPS`."""
    B = len(dist0)
    cur_t = start_step
    succ_any = np.zeros(B, dtype=bool)
    succ_last = np.zeros(B, dtype=bool)

    if init_cmds is not None:
        for s_i in range(init_cmds.shape[1]):
            if cur_t >= MAX_STEPS:
                break
            info, actual = execute(b, init_cmds[:, s_i].copy())
            pc, prop, goal = observe(b, task)
            hist.push(pc, prop, goal, actual)
            s_arr = info['success'].cpu().numpy() if torch.is_tensor(info['success']) else np.asarray(info['success'])
            succ_last = s_arr.reshape(-1).astype(bool)
            succ_any |= succ_last
            cur_t += 1

    rem = 0
    chk = None
    ptr = 0
    dt_val = 0.25 * float(exec_k)
    while cur_t < MAX_STEPS:
        if rem <= 0:
            chk = _sample_nom(model, hist, task_id, dt_val, steps_ode, seed_base + cur_t * 19, device)
            if adapt_slip is not None:
                # Endpoint-preserving pairwise acceleration smoothing + pinch consolidation when slip detected!
                high_slip = (adapt_slip > 0.008)[:, None]
                m01 = 0.5 * (chk[:, 0, :3] + chk[:, 1, :3])
                m23 = 0.5 * (chk[:, 2, :3] + chk[:, 3, :3])
                chk[:, 0, :3] = np.where(high_slip, m01, chk[:, 0, :3])
                chk[:, 1, :3] = np.where(high_slip, m01, chk[:, 1, :3])
                chk[:, 2, :3] = np.where(high_slip, m23, chk[:, 2, :3])
                chk[:, 3, :3] = np.where(high_slip, m23, chk[:, 3, :3])
                need_pinch = (adapt_slip > 0.008)[:, None] & (chk[:, :, 3] < 0.25)
                chk[:, :, 3] = np.where(need_pinch, -1.0, chk[:, :, 3])
            rem = int(exec_k)
            ptr = 0
        cmd = chk[:, ptr].copy()
        ptr += 1
        rem -= 1
        info, actual = execute(b, cmd)
        pc, prop, goal = observe(b, task)
        hist.push(pc, prop, goal, actual)
        s_arr = info['success'].cpu().numpy() if torch.is_tensor(info['success']) else np.asarray(info['success'])
        succ_last = s_arr.reshape(-1).astype(bool)
        succ_any |= succ_last
        cur_t += 1

    priv_end = privileged(b, task)
    dist_end = np.linalg.norm(priv_end['obj_pos'] - priv_end['goal_pos'], axis=-1)
    prog_norm = np.clip((dist0 - dist_end) / np.maximum(dist0, 0.05), -0.5, 1.0)
    # Continuous empirical value in [0, 1]: exact binary success + smooth dense physical stability tie-break
    y_val = np.clip(0.84 * succ_last.astype(np.float32) + 0.06 * succ_any.astype(np.float32) + 0.10 * np.clip(prog_norm, 0.0, 1.0), 0.0, 1.0)
    return y_val.astype(np.float32), succ_last


def _restore_snap(env, b, seeds: list, snap, step: int):
    restore(b, snap, step)


@torch.no_grad()
def _compute_opt_chunk_12(env, b, seeds: list, saved_snap, t_fork: int, task: str, mu_label: float) -> np.ndarray:
    """Roll out privileged `teacher_v2` (slip-damped when `mu_label < 0.45`) for 12 steps to get `a_win_opt`."""
    _restore_snap(env, b, seeds, saved_snap, t_fork)
    acts = []
    damp = 0.76 if mu_label < 0.45 else 1.0
    for s_i in range(12):
        cmd = teacher_v2(b, task)
        if damp < 1.0:
            cmd[:, :3] = np.clip(cmd[:, :3] * damp, -0.68, 0.68)
        _, actual = execute(b, cmd)
        acts.append(actual.astype(np.float32))
    return np.stack(acts, axis=1)  # (B, 12, 4)


@torch.no_grad()
def collect_ms_tcd(ckpt_aux: Path, out_pt: Path, batch_size: int = 32, append_late_phases: bool = False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(ckpt_aux, map_location=device, weights_only=False)
    model = CDJEPAManiSkillPolicy(mode=ck['mode'], dim=320, depth=6, horizon=12, num_horizons=4).to(device)
    model.load_state_dict(ck['weights'])
    model.eval()

    buf = {
        'pc0': [], 'st0': [], 'phys_cur': [], 'phys_params': [], 'task_id': [],
        'a_nom': [], 'a_probe': [], 'a_win_opt': [],
        'pc_f2_nom': [], 'st_f2_nom': [], 'phys_f2_nom': [],
        'pc_f2_prb': [], 'st_f2_prb': [], 'phys_f2_prb': [],
        'y_val5': [], 'succ5': [],
        'slip_k2': [], 'slip_k4': [], 'probe_slip_obs': [], 'qdot_jump': [],
    }

    t0 = time.time()
    if append_late_phases:
        # Disjoint FIT-split seeds (32..63 < 80) covering approach (t=4), pre-stack alignment/release (t=28, 34), & terminal hold (t=40)!
        task_seed_cfg = [
            ('stack', [np.arange(6200032, 6200064)]),
            ('pick', [np.arange(6100032, 6100064)]),
        ]
        regimes_to_run = ('native', 'train_slip_mod')
        norm_forks = (4, 28, 40)
        rec_forks = (34,)
    else:
        # Strictly FIT-split seeds (<6200080 for stack, <6100080 for pick): 32 fit seeds/task x 4 regimes x 3 forks = 768 states (3,840 rollouts)
        task_seed_cfg = [
            ('stack', [np.arange(6200000, 6200032)]),
            ('pick', [np.arange(6100000, 6100032)]),
        ]
        regimes_to_run = ('native', 'train_slip_mod', 'train_light_low', 'train_heavy_high')
        norm_forks = (10,)
        rec_forks = (16, 24)

    for task, seed_batches in task_seed_cfg:
        tid_val = TASK_MAP[task]
        dp = load_dp3(task)
        for s_arr in seed_batches:
            seeds = list(map(int, s_arr))
            assert_not_reserved(task, seeds)
            assert max(seeds) < (6200080 if task == 'stack' else 6100080), f'Non-fit seed used: {max(seeds)}'
            B = len(seeds)
            task_id = torch.full((B,), tid_val, dtype=torch.long, device=device)

            for reg_name in regimes_to_run:
                env = make_env(task, B)
                try:
                    b = env.unwrapped
                    mass_s, mu_s = apply_ms_physics_regime(env, task, reg_name, seeds)
                    phys_param_arr = np.tile(np.array([[mass_s, mu_s]], dtype=np.float32), (B, 1))

                    fork_snaps = []

                    # 1. Normal trajectory snapshots across requested fork steps
                    pc, prop, goal = observe(b, task)
                    priv0 = privileged(b, task)
                    dist0_norm = np.linalg.norm(priv0['obj_pos'] - priv0['goal_pos'], axis=-1).astype(np.float32)
                    hist = History(pc, prop, goal)
                    rem, chk, ptr = 0, None, 0
                    for t in range(0, max(norm_forks) + 2):
                        if t in norm_forks:
                            fork_snaps.append((t, _snapshot_state(b), hist.copy(), dist0_norm.copy(), f'norm_{t}'))
                        if rem <= 0:
                            chk = _sample_nom(model, hist, task_id, 0.50, 8, 81000 + seeds[0] + t * 13, device)
                            rem, ptr = 2, 0
                        _, actual = execute(b, chk[:, ptr].copy())
                        ptr += 1; rem -= 1
                        pc, prop, goal = observe(b, task)
                        hist.push(pc, prop, goal, actual)

                    # 2. Perturbed recovery snapshots across requested fork steps
                    env.reset(seed=seeds)
                    pc, prop, goal = observe(b, task)
                    priv0_r = privileged(b, task)
                    dist0_rec = np.linalg.norm(priv0_r['obj_pos'] - priv0_r['goal_pos'], axis=-1).astype(np.float32)
                    hist_r = History(pc, prop, goal)
                    prop_dp = None
                    for t in range(0, max(rec_forks) + 1):
                        if t in rec_forks:
                            fork_snaps.append((t, _snapshot_state(b), hist_r.copy(), dist0_rec.copy(), f'rec_{t}'))
                        if t < TAKEOVER:
                            if t % CHUNK == 0:
                                prop_dp = dp3_chunk(dp, hist_r, seeds, t)
                            cmd = prop_dp[:, t % CHUNK].copy()
                            if t in (12, 13):
                                perturb(cmd, seeds, task)
                        else:
                            if (t - TAKEOVER) % 2 == 0:
                                chk_r = _sample_nom(model, hist_r, task_id, 0.50, 8, 91000 + seeds[0] + t * 17, device)
                            cmd = chk_r[:, (t - TAKEOVER) % 2].copy()
                        _, actual = execute(b, cmd)
                        pc, prop, goal = observe(b, task)
                        hist_r.push(pc, prop, goal, actual)

                    # Now evaluate all 5 counterfactual branches from each exact snapshot!
                    for t_fork, snap, h_fork, d0_arr, tag in fork_snaps:
                        obs_f = h_fork.obs()
                        pc0_np = obs_f['pc'].astype(np.float16)
                        st0_np = np.concatenate([obs_f['prop'], obs_f['goal'], obs_f['prev']], axis=-1).astype(np.float32)

                        _restore_snap(env, b, seeds, snap, t_fork)
                        phys_cur = _extract_12d_phys(b, task, d0_arr)
                        seed_fork = 500000 + seeds[0] * 29 + t_fork * 97
                        a_nom = _sample_nom(model, h_fork, task_id, 0.50, 10, seed_fork, device)
                        a_probe = _build_probe_chunk(a_nom, pc0_np, st0_np)
                        a_win_opt = _compute_opt_chunk_12(env, b, seeds, snap, t_fork, task, mu_s)

                        # Branch 1: open_k4 (commitment k=4)
                        _restore_snap(env, b, seeds, snap, t_fork)
                        h_b1 = h_fork.copy()
                        for s_i in range(4):
                            _, act_s = execute(b, a_nom[:, s_i].copy())
                            pc_s, pr_s, gl_s = observe(b, task)
                            h_b1.push(pc_s, pr_s, gl_s, act_s)
                        slip_k4 = _public_slip_metric(h_b1)
                        y_op4, s_op4 = _run_continuation_to_end(
                            b, task, t_fork + 4, h_b1, model, task_id, d0_arr, seed_fork + 1000, device, exec_k=4,
                        )

                        # Branch 2: open_k3 (commitment k=3)
                        _restore_snap(env, b, seeds, snap, t_fork)
                        y_op3, s_op3 = _run_continuation_to_end(
                            b, task, t_fork, h_fork.copy(), model, task_id, d0_arr, seed_fork + 1000, device,
                            exec_k=3, init_cmds=a_nom[:, :3],
                        )

                        # Shared 2-step physical execution of `a_nom[:, :2]` -> snapshot `snap_nom2`
                        _restore_snap(env, b, seeds, snap, t_fork)
                        h_true2 = h_fork.copy()
                        act2_list = []
                        for s_i in range(2):
                            _, act_s = execute(b, a_nom[:, s_i].copy())
                            act2_list.append(act_s)
                            pc_s, pr_s, gl_s = observe(b, task)
                            h_true2.push(pc_s, pr_s, gl_s, act_s)
                        snap_nom2 = _snapshot_state(b)
                        obs_t2 = h_true2.obs()
                        pc_f2_nom = obs_t2['pc'].astype(np.float16)
                        st_f2_nom = np.concatenate([obs_t2['prop'], obs_t2['goal'], obs_t2['prev']], axis=-1).astype(np.float32)
                        phys_f2_nom = _extract_12d_phys(b, task, d0_arr)
                        slip_k2 = _public_slip_metric(h_true2)

                        # Branch 3: resamp_k2 (BLIND re-sample at t+2 with identical noise seed `seed_fork + 555`)
                        h_blind2 = _build_blind_hist(h_fork, act2_list[0], act2_list[1])
                        a_blind_t2 = _sample_nom(model, h_blind2, task_id, 0.50, 8, seed_fork + 555, device)
                        _restore_snap(env, b, seeds, snap_nom2, t_fork + 2)
                        y_res2, s_res2 = _run_continuation_to_end(
                            b, task, t_fork + 2, h_true2.copy(), model, task_id, d0_arr, seed_fork + 1000, device,
                            exec_k=2, init_cmds=a_blind_t2[:, :2],
                        )

                        # Branch 4: reobs_k2 (TRUE observation o_{t+2} with identical noise seed `seed_fork + 555`)
                        a_true_t2 = _sample_nom(model, h_true2, task_id, 0.50, 8, seed_fork + 555, device)
                        qdot_jump = np.linalg.norm(a_true_t2[:, 0, :3] - act2_list[-1][:, :3], axis=-1).astype(np.float32)
                        _restore_snap(env, b, seeds, snap_nom2, t_fork + 2)
                        y_reo2, s_reo2 = _run_continuation_to_end(
                            b, task, t_fork + 2, h_true2.copy(), model, task_id, d0_arr, seed_fork + 1000, device,
                            exec_k=2, init_cmds=a_true_t2[:, :2],
                        )

                        # Branch 5: probe_k2 (Endpoint-preserving Newtonian probing `a_probe[:, :2]` + slip-aware continuation)
                        _restore_snap(env, b, seeds, snap, t_fork)
                        h_prb2 = h_fork.copy()
                        for s_i in range(2):
                            _, act_s = execute(b, a_probe[:, s_i].copy())
                            pc_s, pr_s, gl_s = observe(b, task)
                            h_prb2.push(pc_s, pr_s, gl_s, act_s)
                        obs_p2 = h_prb2.obs()
                        pc_f2_prb = obs_p2['pc'].astype(np.float16)
                        st_f2_prb = np.concatenate([obs_p2['prop'], obs_p2['goal'], obs_p2['prev']], axis=-1).astype(np.float32)
                        phys_f2_prb = _extract_12d_phys(b, task, d0_arr)
                        prb_slip_obs = _public_slip_metric(h_prb2)
                        y_prb2, s_prb2 = _run_continuation_to_end(
                            b, task, t_fork + 2, h_prb2, model, task_id, d0_arr, seed_fork + 1000, device,
                            exec_k=2, adapt_slip=prb_slip_obs,
                        )

                        buf['pc0'].append(pc0_np)
                        buf['st0'].append(st0_np)
                        buf['phys_cur'].append(phys_cur)
                        buf['phys_params'].append(phys_param_arr)
                        buf['task_id'].append(np.full(B, tid_val, dtype=np.int64))
                        buf['a_nom'].append(a_nom)
                        buf['a_probe'].append(a_probe)
                        buf['a_win_opt'].append(a_win_opt)
                        buf['pc_f2_nom'].append(pc_f2_nom)
                        buf['st_f2_nom'].append(st_f2_nom)
                        buf['phys_f2_nom'].append(phys_f2_nom)
                        buf['pc_f2_prb'].append(pc_f2_prb)
                        buf['st_f2_prb'].append(st_f2_prb)
                        buf['phys_f2_prb'].append(phys_f2_prb)
                        buf['y_val5'].append(np.stack([y_op4, y_op3, y_res2, y_reo2, y_prb2], axis=-1))
                        buf['succ5'].append(np.stack([s_op4, s_op3, s_res2, s_reo2, s_prb2], axis=-1))
                        buf['slip_k2'].append(slip_k2)
                        buf['slip_k4'].append(slip_k4)
                        buf['probe_slip_obs'].append(prb_slip_obs)
                        buf['qdot_jump'].append(qdot_jump)

                    s_recent = np.concatenate(buf['succ5'][-3:], axis=0)
                    print(f"[MS-TCD-Collect {task} {reg_name} s={seeds[0]}] "
                          f"op4={s_recent[:,0].mean():.2f} op3={s_recent[:,1].mean():.2f} "
                          f"res2={s_recent[:,2].mean():.2f} reo2={s_recent[:,3].mean():.2f} "
                          f"prb2={s_recent[:,4].mean():.2f} ({time.time()-t0:.1f}s)", flush=True)
                finally:
                    env.close()

    packed = {k: torch.from_numpy(np.concatenate(v, axis=0)) for k, v in buf.items()}
    if append_late_phases and out_pt.exists():
        prev_pt = torch.load(out_pt, map_location='cpu', weights_only=False)
        packed = {k: torch.cat([prev_pt[k], packed[k]], dim=0) for k in packed}
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(packed, out_pt)
    s_all = packed['succ5'].float().mean(dim=0).tolist()
    y_all = packed['y_val5'].float().mean(dim=0).tolist()
    print(f"\n[MS-TCD-Collect COMPLETE] N={len(packed['task_id'])} states in {time.time()-t0:.1f}s -> {out_pt}", flush=True)
    print(f"  Mean Succ [op4, op3, res2, reo2, prb2]: {[round(x, 4) for x in s_all]}", flush=True)
    print(f"  Mean YVal [op4, op3, res2, reo2, prb2]: {[round(x, 4) for x in y_all]}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--aux-ckpt', type=Path,
                   default=Path('models/maniskill3/aux_base_trunk.pt'))
    p.add_argument('--out', type=Path,
                   default=Path('data/external_raw/data_ms_tcd_branches/fit_ms_tcd_branches.pt'))
    p.add_argument('--append-late-phases', action='store_true')
    a = p.parse_args()
    collect_ms_tcd(a.aux_ckpt, a.out, append_late_phases=a.append_late_phases)


if __name__ == '__main__':
    main()
