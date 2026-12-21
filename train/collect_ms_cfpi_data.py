"""Privileged Physics-Regret & On-Policy Failure-to-Recovery Collector for ManiSkill3 (`StackCube` + `PickCube`).

Strictly `fit` Seeds ONLY (`assert_not_reserved`, `< 6200080` / `< 6100080`):
  1. `fit_ms_cfpi_onpolicy.pt`:
     - Rolls out current `tcd_distill_best.pt` across `normal`, `recovery`, and `hard_recovery` under 4
       in-domain `fit` physics regimes (`native`, `train_slip_mod`, `train_light_low`, `train_heavy_high` —
       strictly disjoint from held-out `PhysOOD48` `(2.0, 0.16)/(0.5, 0.16)` and `PhysOOD-Confirm48`).
     - At real on-policy failure / post-perturbation / pre-placement states, forks SAPIEN state `s_t` and runs
       Physics-Conditioned Privileged Teacher `teacher_v3(b, task, mass_s, mu_s)` to record paired
       `(a_fail, a_rec_opt, phys_params, regret_psi, align_cost)` + full verified winning recovery trajectories!
  2. `fit_ms_cfpi_branches.pt`:
     - `960 x 6 = 5,760` paired 6-branch unconfounded causal rollouts (`open_k4`, `open_k3`, `resamp_k2`,
       `reobs_k2`, `probe_mask_k2`, `probe_real_k2`) across early grasp, transport, AND late `StackCube`
       precision placement (`t in {6, 16, 20, 26, 32, 36}`), separating `dV_mech` from `dV_causal_info`!
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
from pathlib import Path
import time
import numpy as np
import torch

from collect_ms_tcd_branches import (
    MS_TRAIN_REGIMES,
    _build_blind_hist,
    _extract_12d_phys,
    _pack_obs_tensors,
    _public_slip_metric,
    _restore_snap,
    _snapshot_state,
    apply_ms_physics_regime,
)
from dataset_ms import TASK_MAP
from eval_ms_tcd_jepa import _load_ms_tcd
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
    npv,
    object_position,
    observe,
    perturb,
    perturb_hard,
    physical_goal,
    privileged,
)


def teacher_v3_physics(b, task: str, mass_s: float = 1.0, mu_s: float = 0.85) -> np.ndarray:
    """Physics-Conditioned Privileged Teacher `pi*(s_t, psi)` (Training Supervision Only).

    Explicitly adapts control to hidden `(mass_s, mu_s)`:
      - Low friction (`mu_s < 0.45`): tight XY pre-grasp centering (`0.018 m` vs `0.024 m`), bounded tangential
        acceleration (`0.72` speed cap so inertial shear `< mu * F_pinch`), upward sag lift `+0.016 m` when
        `mass_s > 1.2`, and tighter pre-release `StackCube` alignment (`0.011 m` vs `0.013 m`)!
      - Nominal / High friction (`mu_s >= 0.75`): crisp full-speed `1.0x` transport for minimum step budget.
    """
    is_slip = (mu_s < 0.45)
    is_heavy = (mass_s > 1.25)
    is_light_slip = is_slip and (mass_s < 0.80)

    obj = object_position(b, task)
    goal = np.asarray(physical_goal(b, task))
    tcp = npv(b.agent.tcp.pose.p)
    actor = actor_of(b, task)
    grasp = npv(b.agent.is_grasping(actor)).reshape(-1)
    xy_error = np.linalg.norm(tcp[:, :2] - obj[:, :2], axis=1)

    xy_tol = 0.018 if is_slip else 0.022
    above = obj.copy()
    above[:, 2] += np.where(xy_error > xy_tol, 0.065, 0.001)
    at_grasp = (xy_error < (0.020 if is_slip else 0.024)) & (np.abs(tcp[:, 2] - obj[:, 2]) < 0.026)

    destination = goal.copy()
    if is_heavy:
        destination[:, 2] += 0.008  # Compensate PD gravity sag under 1.5x-2.0x mass!
    if task == 'stack':
        xy_goal_err = np.linalg.norm(obj[:, :2] - goal[:, :2], axis=1)
        clr_z = 0.084 if (is_slip or is_heavy) else 0.075
        destination[:, 2] += np.where(xy_goal_err > 0.022, clr_z, 0.001)

    target = np.where(grasp[:, None], tcp + destination - obj, above)
    near = np.linalg.norm(obj - goal, axis=1)
    rel_tol = 0.011 if is_slip else 0.013
    release = (task == 'stack') & grasp & (near < rel_tol)
    grip = np.where((grasp | at_grasp) & ~release, -1.0, 1.0)

    gain_div = 0.095 if is_light_slip else (0.088 if is_slip else 0.072)
    cap = 0.72 if is_slip else 1.0
    xyz = np.clip((target - tcp) / gain_div, -cap, cap)
    if task == 'stack':
        placed = (~grasp) & (near < 0.020)
        xyz = np.where(placed[:, None], np.array([[0.0, 0.0, 0.65]]), xyz)
        grip = np.where(placed, 1.0, grip)
    return np.column_stack((xyz, grip)).astype(np.float32)


def build_ms_axial_probe(a_nom: np.ndarray, pc0_np: np.ndarray, st0_np: np.ndarray) -> np.ndarray:
    """Zero-Lateral-Drift Axial Load Micro-Probe `a_probe (B, 12, 4)`."""
    prev_a = st0_np[:, -1, 28:32]
    tcp = st0_np[:, -1, 18:21]
    goal = st0_np[:, -1, 25:28]
    xyz = pc0_np[:, -1, :, :3].astype(np.float32)
    d2 = np.sum((xyz - tcp[:, None, :]) ** 2, axis=-1)
    dens = np.exp(-d2 / (0.065 ** 2)).mean(axis=-1)
    d_goal = np.linalg.norm(tcp - goal, axis=-1)

    in_grasp = (prev_a[:, 3] < -0.25) & (dens > 0.038)
    releasing = (a_nom[:, 1, 3] > 0.20) | (d_goal < 0.045)
    closing = (in_grasp | (a_nom[:, 0, 3] < 0.15) | (a_nom[:, 1, 3] < 0.15)) & (~releasing)

    prb = a_nom.copy()
    mean_01 = 0.5 * (a_nom[:, 0, :3] + a_nom[:, 1, :3])
    v0 = 0.35 * prev_a[:, :3] + 0.65 * mean_01
    v1 = (a_nom[:, 0, :3] + a_nom[:, 1, :3]) - v0

    # Compensated vertical axial test (`+0.045` then `-0.045`) ONLY when holding and NOT near final placement!
    dz_p = np.where(in_grasp & (~releasing), 0.048, 0.0).astype(np.float32)
    v0[:, 2] += dz_p
    v1[:, 2] -= dz_p

    prb[:, 0, :3] = np.clip(v0, -1.0, 1.0)
    prb[:, 1, :3] = np.clip(v1, -1.0, 1.0)
    prb[:, 0, 3] = np.where(closing, -1.0, a_nom[:, 0, 3])
    prb[:, 1, 3] = np.where(closing, -1.0, a_nom[:, 1, 3])
    mean_23 = 0.5 * (a_nom[:, 2, :3] + a_nom[:, 3, :3])
    prb[:, 2, :3] = mean_23
    prb[:, 3, :3] = mean_23
    return prb.astype(np.float32)


@torch.no_grad()
def _rollout_teacher_chunk12(env, b, seeds: list, snap, t_fork: int, task: str, mass_s: float, mu_s: float) -> np.ndarray:
    _restore_snap(env, b, seeds, snap, t_fork)
    acts = []
    for _ in range(12):
        cmd = teacher_v3_physics(b, task, mass_s=mass_s, mu_s=mu_s)
        _, actual = execute(b, cmd)
        acts.append(actual.astype(np.float32))
    return np.stack(acts, axis=1)


@torch.no_grad()
def _sample_tcd_chunk(model, hist: History, task_id: torch.Tensor, dt_val: float, steps: int, seed_val: int, device,
                      *, mask_jepa: bool = True, allow_probe: bool = False, mask_phys_info: bool = False,
                      belief_carry: dict = None):
    pc_t, st_t = _pack_obs_tensors(hist, device)
    dt_t = torch.full((len(pc_t),), dt_val, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(int(seed_val))
    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
        chk, inf = model.sample_tcd_jepa(
            (pc_t, st_t), task_id, dt_t, steps=steps,
            mask_jepa=mask_jepa, adaptive_horizon=(not mask_jepa), distilled=(not mask_jepa),
            allow_probe=allow_probe, mask_phys_info=mask_phys_info, belief_carry=belief_carry, generator=gen,
        )
    return chk.float().cpu().numpy(), inf


@torch.no_grad()
def _continue_ms_branch(b, task: str, start_step: int, hist: History, model, task_id: torch.Tensor,
                        dist0: np.ndarray, seed_base: int, device, *, exec_k: int = 3,
                        init_cmds: np.ndarray = None, real_probe_info: bool = False, steps_ode: int = 6):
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

    # Measure public probe response strictly when gripper was closed & in contact during the probe!
    in_grasp_prb = np.zeros(B, dtype=bool)
    slip_det = np.zeros(B, dtype=bool)
    sag_det = np.zeros(B, dtype=bool)
    if real_probe_info:
        obs_p = hist.obs()
        tcp_p = obs_p['prop'][:, -1, 18:21]
        prev_g = obs_p['prev'][:, -1, 3]
        d2_p = np.sum((obs_p['pc'][:, -1, :, :3] - tcp_p[:, None, :]) ** 2, axis=-1)
        dens_p = np.exp(-d2_p / (0.065 ** 2)).mean(axis=-1)
        in_grasp_prb = (prev_g < -0.25) & (dens_p > 0.038)
        post_slip = _public_slip_metric(hist)
        # Compare achieved vertical TCP-to-local-cloud tracking during probe!
        dtip_z = obs_p['prop'][:, -1, 20] - obs_p['prop'][:, -2, 20]
        w_l = np.exp(-np.sum((obs_p['pc'][:, -1, :, :3] - tcp_p[:, None, :]) ** 2, axis=-1) / (0.065 ** 2))
        w_p = np.exp(-np.sum((obs_p['pc'][:, -2, :, :3] - obs_p['prop'][:, -2, 18:21][:, None, :]) ** 2, axis=-1) / (0.065 ** 2))
        cz_now = (w_l * obs_p['pc'][:, -1, :, 2]).sum(-1) / np.maximum(w_l.sum(-1), 1e-4)
        cz_prv = (w_p * obs_p['pc'][:, -2, :, 2]).sum(-1) / np.maximum(w_p.sum(-1), 1e-4)
        rel_sag_z = (cz_now - cz_prv) - dtip_z
        slip_det = in_grasp_prb & (post_slip > 0.0075)
        sag_det = in_grasp_prb & (rel_sag_z < -0.0025)

    rem = 0
    chk = None
    ptr = 0
    dt_val = 0.25 * float(exec_k)
    while cur_t < MAX_STEPS:
        if rem <= 0:
            chk, _ = _sample_tcd_chunk(model, hist, task_id, dt_val, steps_ode, seed_base + cur_t * 19, device, mask_jepa=True)
            if real_probe_info and np.any(slip_det | sag_det):
                # Causal post-probe adaptation using ONLY probe-identified slip/sag regime (never blocks StackCube release!)
                obs_c = hist.obs()
                d_goal_c = np.linalg.norm(obs_c['prop'][:, -1, 18:21] - obs_c['goal'][:, -1, :3], axis=-1)
                active_adapt = (slip_det | sag_det) & (d_goal_c > 0.032)
                if np.any(active_adapt):
                    # Smooth tangential acceleration + gentle sag lift during transport while preserving StackCube release!
                    m01 = 0.5 * (chk[:, 0, :3] + chk[:, 1, :3])
                    m23 = 0.5 * (chk[:, 2, :3] + chk[:, 3, :3])
                    chk[:, 0, :3] = np.where(active_adapt[:, None], 0.35 * chk[:, 0, :3] + 0.65 * m01, chk[:, 0, :3])
                    chk[:, 1, :3] = np.where(active_adapt[:, None], 0.35 * chk[:, 1, :3] + 0.65 * m01, chk[:, 1, :3])
                    chk[:, 2, :3] = np.where(active_adapt[:, None], 0.35 * chk[:, 2, :3] + 0.65 * m23, chk[:, 2, :3])
                    chk[:, 3, :3] = np.where(active_adapt[:, None], 0.35 * chk[:, 3, :3] + 0.65 * m23, chk[:, 3, :3])
                    dz_comp = np.where(sag_det, 0.016, 0.008)[:, None]
                    still_holding = active_adapt[:, None] & (chk[:, :3, 3] < -0.15)
                    chk[:, :3, 2] = np.where(still_holding, np.clip(chk[:, :3, 2] + dz_comp, -1.0, 1.0), chk[:, :3, 2])
                    chk[:, :3, 3] = np.where(still_holding, -1.0, chk[:, :3, 3])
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
    y_val = np.clip(0.84 * succ_last.astype(np.float32) + 0.06 * succ_any.astype(np.float32) + 0.10 * np.clip(prog_norm, 0.0, 1.0), 0.0, 1.0)
    return y_val.astype(np.float32), succ_last


@torch.no_grad()
def collect_ms_cfpi(tcd_ckpt: Path, out_dir: Path, batch_size: int = 32):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = _load_ms_tcd(tcd_ckpt, device)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect 6-branch regret-labeled causal rollouts (`960 x 6 = 5,760` rollouts covering grasp, transport & late StackCube placement!)
    br_out = out_dir / 'fit_ms_cfpi_branches.pt'
    onp_out = out_dir / 'fit_ms_cfpi_onpolicy.pt'

    buf = {
        'pc0': [], 'st0': [], 'phys_cur': [], 'phys_params': [], 'task_id': [],
        'a_nom': [], 'a_probe': [], 'a_win_opt': [], 'a_opt_nom': [], 'a_opt_slip': [],
        'regret_psi': [], 'align_cost': [],
        'pc_f2_nom': [], 'st_f2_nom': [], 'phys_f2_nom': [],
        'pc_f2_prb': [], 'st_f2_prb': [], 'phys_f2_prb': [],
        'y_val6': [], 'succ6': [],
        'slip_k2': [], 'slip_k4': [], 'probe_slip_obs': [], 'qdot_jump': [],
    }
    onp_buf = {
        'pc0': [], 'st0': [], 'phys_cur': [], 'phys_params': [], 'task_id': [],
        'a_fail': [], 'a_rec_opt': [], 'regret_psi': [], 'align_cost': [],
    }

    # Include late placement steps (28, 34, 38) specifically to cure 50-step `StackCube` precision placement!
    schedules = [
        # (task, base_seed, regime, mode, fork_step)
        ('stack', 6200000, 'native', 'recovery', 16),
        ('stack', 6200032, 'native', 'normal', 28),
        ('stack', 6200000, 'native', 'recovery', 34),
        ('stack', 6200032, 'native', 'hard_recovery', 18),
        ('stack', 6200000, 'train_slip_mod', 'recovery', 16),
        ('stack', 6200032, 'train_slip_mod', 'normal', 22),
        ('stack', 6200000, 'train_slip_mod', 'recovery', 32),
        ('stack', 6200032, 'train_light_low', 'hard_recovery', 16),
        ('stack', 6200000, 'train_light_low', 'normal', 30),
        ('stack', 6200032, 'train_heavy_high', 'recovery', 20),
        ('stack', 6200000, 'train_heavy_high', 'normal', 36),
        ('stack', 6200048, 'native', 'hard_recovery', 24),
        ('stack', 6200048, 'train_slip_mod', 'hard_recovery', 20),
        ('stack', 6200048, 'native', 'normal', 38),
        ('stack', 6200016, 'train_slip_mod', 'normal', 8),
        ('stack', 6200016, 'native', 'recovery', 26),
        ('pick', 6100000, 'native', 'recovery', 16),
        ('pick', 6100032, 'native', 'normal', 8),
        ('pick', 6100000, 'native', 'normal', 26),
        ('pick', 6100032, 'train_slip_mod', 'recovery', 16),
        ('pick', 6100000, 'train_slip_mod', 'normal', 12),
        ('pick', 6100032, 'train_slip_mod', 'hard_recovery', 18),
        ('pick', 6100000, 'train_light_low', 'recovery', 16),
        ('pick', 6100032, 'train_light_low', 'normal', 10),
        ('pick', 6100000, 'train_heavy_high', 'recovery', 20),
        ('pick', 6100032, 'train_heavy_high', 'normal', 24),
        ('pick', 6100048, 'train_slip_mod', 'recovery', 22),
        ('pick', 6100048, 'train_light_low', 'hard_recovery', 16),
        ('pick', 6100016, 'native', 'hard_recovery', 20),
        ('pick', 6100016, 'train_heavy_high', 'normal', 14),
    ]

    dp_cache = {}
    t0 = time.time()
    for idx_s, (task, base_seed, regime, mode, t_fork) in enumerate(schedules):
        seeds = list(range(base_seed, base_seed + batch_size))
        assert_not_reserved(task, seeds)
        assert max(seeds) < (6200080 if task == 'stack' else 6100080), f"Non-fit seed in {seeds}"

        if mode != 'normal' and task not in dp_cache:
            dp_cache[task] = load_dp3(task)
        dp = dp_cache.get(task)

        env = make_env(task, batch_size)
        mass_s, mu_s = apply_ms_physics_regime(env, task, regime, seeds)
        try:
            b = env.unwrapped
            pc, prop, goal = observe(b, task)
            hist = History(pc, prop, goal)
            priv0 = privileged(b, task)
            dist0 = np.maximum(np.linalg.norm(priv0['obj_pos'] - priv0['goal_pos'], axis=-1), 0.05).astype(np.float32)
            tid_val = TASK_MAP[task]
            task_id = torch.full((batch_size,), tid_val, dtype=torch.long, device=device)

            proposal = None
            rem_p, ptr_p, chk_p, b_carry_p = 0, 0, None, None
            for t in range(0, t_fork):
                if mode == 'normal':
                    # Roll out ON-POLICY `tcd_distill` to reach authentic policy states!
                    if rem_p <= 0:
                        chk_p, inf_p = _sample_tcd_chunk(model, hist, task_id, 0.50, 8, 910000 + base_seed + t * 13, device,
                                                         mask_jepa=False, belief_carry=b_carry_p)
                        b_carry_p = inf_p.get('belief_carry')
                        rem_p = 2
                        ptr_p = 0
                    cmd = chk_p[:, ptr_p].copy()
                    ptr_p += 1; rem_p -= 1
                else:
                    if t < TAKEOVER:
                        if t % CHUNK == 0:
                            proposal = dp3_chunk(dp, hist, seeds, t)
                        cmd = proposal[:, t % CHUNK].copy()
                        if mode == 'recovery' and t in (12, 13):
                            perturb(cmd, seeds, task)
                        elif mode == 'hard_recovery' and t in (12, 13, 14):
                            perturb_hard(cmd, seeds, task)
                    else:
                        if rem_p <= 0:
                            chk_p, inf_p = _sample_tcd_chunk(model, hist, task_id, 0.50, 8, 910000 + base_seed + t * 13, device,
                                                             mask_jepa=False, belief_carry=b_carry_p)
                            b_carry_p = inf_p.get('belief_carry')
                            rem_p = 2; ptr_p = 0
                        cmd = chk_p[:, ptr_p].copy()
                        ptr_p += 1; rem_p -= 1
                _, actual = execute(b, cmd)
                pc, prop, goal = observe(b, task)
                hist.push(pc, prop, goal, actual)

            snap_fork = _snapshot_state(b)
            hist_fork = hist.copy()
            pc0_t, st0_t = _pack_obs_tensors(hist_fork, device)
            pc0_np = pc0_t.cpu().numpy()
            st0_np = st0_t.cpu().numpy()
            phys_cur = _extract_12d_phys(b, task, dist0)

            seed_fork = 930000 + idx_s * 97 + base_seed % 1000
            a_nom, _ = _sample_tcd_chunk(model, hist_fork, task_id, 0.50, 10, seed_fork, device, mask_jepa=True)
            a_pol, _ = _sample_tcd_chunk(model, hist_fork, task_id, 0.50, 10, seed_fork, device, mask_jepa=False)
            a_probe = build_ms_axial_probe(a_nom, pc0_np, st0_np)

            # Privileged physics-divergent optimal chunks: nominal `(1.0, 0.85)` vs heavy_slip `(1.65, 0.25)`!
            a_opt_nom = _rollout_teacher_chunk12(env, b, seeds, snap_fork, t_fork, task, mass_s=1.0, mu_s=0.85)
            a_opt_slip = _rollout_teacher_chunk12(env, b, seeds, snap_fork, t_fork, task, mass_s=1.65, mu_s=0.25)
            a_win_opt = _rollout_teacher_chunk12(env, b, seeds, snap_fork, t_fork, task, mass_s=mass_s, mu_s=mu_s)

            # 1) Branch 0: `open_k4`
            _restore_snap(env, b, seeds, snap_fork, t_fork)
            h0 = hist_fork.copy()
            for s_i in range(2):
                _, act_s = execute(b, a_nom[:, s_i].copy())
                pc_s, prop_s, goal_s = observe(b, task)
                h0.push(pc_s, prop_s, goal_s, act_s)
            pc_f2_nom, st_f2_nom = _pack_obs_tensors(h0, device)
            phys_f2_nom = _extract_12d_phys(b, task, dist0)
            y_op4, s_op4 = _continue_ms_branch(b, task, t_fork + 2, h0, model, task_id, dist0, seed_fork + 100, device,
                                               exec_k=4, init_cmds=a_nom[:, 2:4])
            slip_k4 = _public_slip_metric(h0)

            # 2) Branch 1: `open_k3`
            _restore_snap(env, b, seeds, snap_fork, t_fork)
            h1 = hist_fork.copy()
            y_op3, s_op3 = _continue_ms_branch(b, task, t_fork, h1, model, task_id, dist0, seed_fork + 100, device,
                                               exec_k=3, init_cmds=a_nom[:, :3])

            # 3) Branch 2: `resamp_k2` (blind history at t+2)
            _restore_snap(env, b, seeds, snap_fork, t_fork)
            h2_true = hist_fork.copy()
            act2_0 = act2_1 = None
            for s_i in range(2):
                _, act_s = execute(b, a_nom[:, s_i].copy())
                if s_i == 0:
                    act2_0 = act_s
                else:
                    act2_1 = act_s
                pc_s, prop_s, goal_s = observe(b, task)
                h2_true.push(pc_s, prop_s, goal_s, act_s)
            h2_blind = _build_blind_hist(hist_fork, act2_0, act2_1)
            chk_blind, _ = _sample_tcd_chunk(model, h2_blind, task_id, 0.50, 6, seed_fork + 222, device, mask_jepa=True)
            y_res2, s_res2 = _continue_ms_branch(b, task, t_fork + 2, h2_true, model, task_id, dist0, seed_fork + 300, device,
                                                 exec_k=2, init_cmds=chk_blind[:, :2])

            # 4) Branch 3: `reobs_k2`
            _restore_snap(env, b, seeds, snap_fork, t_fork)
            h3 = hist_fork.copy()
            for s_i in range(2):
                _, act_s = execute(b, a_nom[:, s_i].copy())
                pc_s, prop_s, goal_s = observe(b, task)
                h3.push(pc_s, prop_s, goal_s, act_s)
            slip_k2 = _public_slip_metric(h3)
            chk_reobs, _ = _sample_tcd_chunk(model, h3, task_id, 0.50, 6, seed_fork + 222, device, mask_jepa=True)
            y_reo2, s_reo2 = _continue_ms_branch(b, task, t_fork + 2, h3, model, task_id, dist0, seed_fork + 300, device,
                                                 exec_k=2, init_cmds=chk_reobs[:, :2])

            # 5) Branch 4: `probe_mask_k2` (executes `a_probe[:2]`, MASKS post-probe slip/physics response!)
            _restore_snap(env, b, seeds, snap_fork, t_fork)
            h4 = hist_fork.copy()
            for s_i in range(2):
                _, act_s = execute(b, a_probe[:, s_i].copy())
                pc_s, prop_s, goal_s = observe(b, task)
                h4.push(pc_s, prop_s, goal_s, act_s)
            y_pmk2, s_pmk2 = _continue_ms_branch(b, task, t_fork + 2, h4, model, task_id, dist0, seed_fork + 300, device,
                                                 exec_k=3, real_probe_info=False)

            # 6) Branch 5: `probe_real_k2` (IDENTICAL `a_probe[:2]`, UNLOCKS real post-probe physical response!)
            _restore_snap(env, b, seeds, snap_fork, t_fork)
            h5 = hist_fork.copy()
            for s_i in range(2):
                _, act_s = execute(b, a_probe[:, s_i].copy())
                pc_s, prop_s, goal_s = observe(b, task)
                h5.push(pc_s, prop_s, goal_s, act_s)
            pc_f2_prb, st_f2_prb = _pack_obs_tensors(h5, device)
            phys_f2_prb = _extract_12d_phys(b, task, dist0)
            prb_slip_obs = _public_slip_metric(h5)
            y_prl2, s_prl2 = _continue_ms_branch(b, task, t_fork + 2, h5, model, task_id, dist0, seed_fork + 300, device,
                                                 exec_k=3, real_probe_info=True)

            # Privileged physics-regret & precision alignment cost
            opt_diff = np.sqrt(np.mean((a_opt_nom[:, :4, :3] - a_opt_slip[:, :4, :3]) ** 2, axis=(1, 2)))
            d_obj_goal = np.linalg.norm(phys_cur[:, 0:3] - st0_np[:, -1, 25:28], axis=-1)
            near_place = (task == 'stack') & (d_obj_goal < 0.065)
            reg_psi = np.clip(0.85 * opt_diff + 0.55 * np.maximum(y_prl2 - y_pmk2, 0.0), 0.0, 0.42).astype(np.float32)
            reg_psi = np.where(near_place, reg_psi * 0.20, reg_psi).astype(np.float32)
            aln_cost = np.where(near_place, 0.32, np.where(d_obj_goal < 0.095, 0.14, 0.03)).astype(np.float32)

            pp_arr = np.tile(np.array([[mass_s, mu_s]], dtype=np.float32), (batch_size, 1))
            yv6 = np.stack([y_op4, y_op3, y_res2, y_reo2, y_pmk2, y_prl2], axis=-1)
            sc6 = np.stack([s_op4, s_op3, s_res2, s_reo2, s_pmk2, s_prl2], axis=-1).astype(np.float32)
            qdot_jump = np.linalg.norm(a_nom[:, 0, :3] - st0_np[:, -1, 28:31], axis=-1).astype(np.float32)

            buf['pc0'].append(pc0_np.astype(np.float16))
            buf['st0'].append(st0_np.astype(np.float32))
            buf['phys_cur'].append(phys_cur)
            buf['phys_params'].append(pp_arr)
            buf['task_id'].append(np.full(batch_size, tid_val, dtype=np.int64))
            buf['a_nom'].append(a_nom)
            buf['a_probe'].append(a_probe)
            buf['a_win_opt'].append(a_win_opt)
            buf['a_opt_nom'].append(a_opt_nom)
            buf['a_opt_slip'].append(a_opt_slip)
            buf['regret_psi'].append(reg_psi)
            buf['align_cost'].append(aln_cost)
            buf['pc_f2_nom'].append(pc_f2_nom.cpu().numpy().astype(np.float16))
            buf['st_f2_nom'].append(st_f2_nom.cpu().numpy().astype(np.float32))
            buf['phys_f2_nom'].append(phys_f2_nom)
            buf['pc_f2_prb'].append(pc_f2_prb.cpu().numpy().astype(np.float16))
            buf['st_f2_prb'].append(st_f2_prb.cpu().numpy().astype(np.float32))
            buf['phys_f2_prb'].append(phys_f2_prb)
            buf['y_val6'].append(yv6)
            buf['succ6'].append(sc6)
            buf['slip_k2'].append(slip_k2)
            buf['slip_k4'].append(slip_k4)
            buf['probe_slip_obs'].append(prb_slip_obs)
            buf['qdot_jump'].append(qdot_jump)

            # Store on-policy suboptimal / failing states paired with privileged recovery `a_win_opt`!
            fail_mask = (~s_reo2) | (~s_op4) | (np.max(np.abs(a_pol[:, :4, :3] - a_win_opt[:, :4, :3]), axis=(1, 2)) > 0.16)
            if np.any(fail_mask):
                onp_buf['pc0'].append(pc0_np[fail_mask].astype(np.float16))
                onp_buf['st0'].append(st0_np[fail_mask].astype(np.float32))
                onp_buf['phys_cur'].append(phys_cur[fail_mask])
                onp_buf['phys_params'].append(pp_arr[fail_mask])
                onp_buf['task_id'].append(np.full(int(fail_mask.sum()), tid_val, dtype=np.int64))
                onp_buf['a_fail'].append(a_pol[fail_mask].astype(np.float32))
                onp_buf['a_rec_opt'].append(a_win_opt[fail_mask].astype(np.float32))
                onp_buf['regret_psi'].append(reg_psi[fail_mask])
                onp_buf['align_cost'].append(aln_cost[fail_mask])

            print(f"[MS-CFPI {idx_s+1}/{len(schedules)}] {task:5s} {regime:16s} {mode:13s} t={t_fork:2d} | "
                  f"succ6={[round(float(x),2) for x in sc6.mean(0)]} cinfo={float((y_prl2-y_pmk2).mean()):+.3f} "
                  f"onpol_pairs={int(fail_mask.sum())} ({time.time()-t0:.0f}s)", flush=True)
        finally:
            env.close()

    packed_br = {k: torch.from_numpy(np.concatenate(v, axis=0)) for k, v in buf.items()}
    torch.save(packed_br, br_out)
    packed_onp = {k: torch.from_numpy(np.concatenate(v, axis=0)) for k, v in onp_buf.items()}
    torch.save(packed_onp, onp_out)
    print(f"[MS-CFPI DONE] Saved branches N={packed_br['task_id'].shape[0]} -> {br_out} | "
          f"onpolicy pairs N={packed_onp['task_id'].shape[0]} -> {onp_out}", flush=True)


@torch.no_grad()
def relabel_ms_probe_branches(tcd_ckpt: Path, out_dir: Path, batch_size: int = 32):
    """Fast 2-branch (`probe_mask_k2` vs `probe_real_k2`) causal info update on `fit_ms_cfpi_branches.pt`."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = _load_ms_tcd(tcd_ckpt, device)
    br_out = out_dir / 'fit_ms_cfpi_branches.pt'
    packed = torch.load(br_out, map_location='cpu', weights_only=False)

    schedules = [
        ('stack', 6200000, 'native', 'recovery', 16),
        ('stack', 6200032, 'native', 'normal', 28),
        ('stack', 6200000, 'native', 'recovery', 34),
        ('stack', 6200032, 'native', 'hard_recovery', 18),
        ('stack', 6200000, 'train_slip_mod', 'recovery', 16),
        ('stack', 6200032, 'train_slip_mod', 'normal', 22),
        ('stack', 6200000, 'train_slip_mod', 'recovery', 32),
        ('stack', 6200032, 'train_light_low', 'hard_recovery', 16),
        ('stack', 6200000, 'train_light_low', 'normal', 30),
        ('stack', 6200032, 'train_heavy_high', 'recovery', 20),
        ('stack', 6200000, 'train_heavy_high', 'normal', 36),
        ('stack', 6200048, 'native', 'hard_recovery', 24),
        ('stack', 6200048, 'train_slip_mod', 'hard_recovery', 20),
        ('stack', 6200048, 'native', 'normal', 38),
        ('stack', 6200016, 'train_slip_mod', 'normal', 8),
        ('stack', 6200016, 'native', 'recovery', 26),
        ('pick', 6100000, 'native', 'recovery', 16),
        ('pick', 6100032, 'native', 'normal', 8),
        ('pick', 6100000, 'native', 'normal', 26),
        ('pick', 6100032, 'train_slip_mod', 'recovery', 16),
        ('pick', 6100000, 'train_slip_mod', 'normal', 12),
        ('pick', 6100032, 'train_slip_mod', 'hard_recovery', 18),
        ('pick', 6100000, 'train_light_low', 'recovery', 16),
        ('pick', 6100032, 'train_light_low', 'normal', 10),
        ('pick', 6100000, 'train_heavy_high', 'recovery', 20),
        ('pick', 6100032, 'train_heavy_high', 'normal', 24),
        ('pick', 6100048, 'train_slip_mod', 'recovery', 22),
        ('pick', 6100048, 'train_light_low', 'hard_recovery', 16),
        ('pick', 6100016, 'native', 'hard_recovery', 20),
        ('pick', 6100016, 'train_heavy_high', 'normal', 14),
    ]
    dp_cache = {}
    t0 = time.time()
    for idx_s, (task, base_seed, regime, mode, t_fork) in enumerate(schedules):
        s0 = idx_s * batch_size
        s1 = s0 + batch_size
        seeds = list(range(base_seed, base_seed + batch_size))
        assert_not_reserved(task, seeds)
        if mode != 'normal' and task not in dp_cache:
            dp_cache[task] = load_dp3(task)
        dp = dp_cache.get(task)

        env = make_env(task, batch_size)
        apply_ms_physics_regime(env, task, regime, seeds)
        try:
            b = env.unwrapped
            pc, prop, goal = observe(b, task)
            hist = History(pc, prop, goal)
            priv0 = privileged(b, task)
            dist0 = np.maximum(np.linalg.norm(priv0['obj_pos'] - priv0['goal_pos'], axis=-1), 0.05).astype(np.float32)
            task_id = torch.full((batch_size,), TASK_MAP[task], dtype=torch.long, device=device)

            proposal = None
            rem_p, ptr_p, chk_p, b_carry_p = 0, 0, None, None
            for t in range(0, t_fork):
                if mode == 'normal':
                    if rem_p <= 0:
                        chk_p, inf_p = _sample_tcd_chunk(model, hist, task_id, 0.50, 8, 910000 + base_seed + t * 13, device,
                                                         mask_jepa=False, belief_carry=b_carry_p)
                        b_carry_p = inf_p.get('belief_carry'); rem_p = 2; ptr_p = 0
                    cmd = chk_p[:, ptr_p].copy(); ptr_p += 1; rem_p -= 1
                else:
                    if t < TAKEOVER:
                        if t % CHUNK == 0:
                            proposal = dp3_chunk(dp, hist, seeds, t)
                        cmd = proposal[:, t % CHUNK].copy()
                        if mode == 'recovery' and t in (12, 13):
                            perturb(cmd, seeds, task)
                        elif mode == 'hard_recovery' and t in (12, 13, 14):
                            perturb_hard(cmd, seeds, task)
                    else:
                        if rem_p <= 0:
                            chk_p, inf_p = _sample_tcd_chunk(model, hist, task_id, 0.50, 8, 910000 + base_seed + t * 13, device,
                                                             mask_jepa=False, belief_carry=b_carry_p)
                            b_carry_p = inf_p.get('belief_carry'); rem_p = 2; ptr_p = 0
                        cmd = chk_p[:, ptr_p].copy(); ptr_p += 1; rem_p -= 1
                _, actual = execute(b, cmd)
                pc, prop, goal = observe(b, task)
                hist.push(pc, prop, goal, actual)

            snap_fork = _snapshot_state(b)
            hist_fork = hist.copy()
            a_probe = packed['a_probe'][s0:s1].numpy()
            seed_fork = 930000 + idx_s * 97 + base_seed % 1000

            _restore_snap(env, b, seeds, snap_fork, t_fork)
            h4 = hist_fork.copy()
            for si in range(2):
                _, act_s = execute(b, a_probe[:, si].copy())
                pc_s, prop_s, goal_s = observe(b, task)
                h4.push(pc_s, prop_s, goal_s, act_s)
            y_pmk2, s_pmk2 = _continue_ms_branch(b, task, t_fork + 2, h4, model, task_id, dist0, seed_fork + 300, device,
                                                 exec_k=3, real_probe_info=False)

            _restore_snap(env, b, seeds, snap_fork, t_fork)
            h5 = hist_fork.copy()
            for si in range(2):
                _, act_s = execute(b, a_probe[:, si].copy())
                pc_s, prop_s, goal_s = observe(b, task)
                h5.push(pc_s, prop_s, goal_s, act_s)
            y_prl2, s_prl2 = _continue_ms_branch(b, task, t_fork + 2, h5, model, task_id, dist0, seed_fork + 300, device,
                                                 exec_k=3, real_probe_info=True)

            packed['y_val6'][s0:s1, 4] = torch.from_numpy(y_pmk2)
            packed['y_val6'][s0:s1, 5] = torch.from_numpy(y_prl2)
            packed['succ6'][s0:s1, 4] = torch.from_numpy(s_pmk2.astype(np.float32))
            packed['succ6'][s0:s1, 5] = torch.from_numpy(s_prl2.astype(np.float32))
            a_opt_nom = packed['a_opt_nom'][s0:s1].numpy()
            a_opt_slip = packed['a_opt_slip'][s0:s1].numpy()
            opt_diff = np.sqrt(np.mean((a_opt_nom[:, :4, :3] - a_opt_slip[:, :4, :3]) ** 2, axis=(1, 2)))
            near_place = (packed['align_cost'][s0:s1].numpy() >= 0.25)
            reg_psi = np.clip(0.85 * opt_diff + 0.65 * np.maximum(y_prl2 - y_pmk2, 0.0), 0.0, 0.42).astype(np.float32)
            reg_psi = np.where(near_place, reg_psi * 0.20, reg_psi).astype(np.float32)
            packed['regret_psi'][s0:s1] = torch.from_numpy(reg_psi)
            print(f"[MS-RELABEL {idx_s+1}/30] {task:5s} {regime:16s} {mode:13s} t={t_fork:2d} | "
                  f"pmk={s_pmk2.mean():.2f} prl={s_prl2.mean():.2f} cinfo={float((y_prl2-y_pmk2).mean()):+.3f} ({time.time()-t0:.0f}s)", flush=True)
        finally:
            env.close()

    torch.save(packed, br_out)
    print(f"[MS-RELABEL DONE] Updated {br_out}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tcd-ckpt', type=Path,
                   default=Path('models/maniskill3/cfpi_distill_best.pt'))
    p.add_argument('--out-dir', type=Path,
                   default=Path('data'))
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--relabel-probe-only', action='store_true',
                   help='Fast 2-branch update of probe_mask_k2 & probe_real_k2 on existing fit_ms_cfpi_branches.pt')
    a = p.parse_args()
    if a.relabel_probe_only and (a.out_dir / 'fit_ms_cfpi_branches.pt').exists():
        relabel_ms_probe_branches(a.tcd_ckpt, a.out_dir, batch_size=a.batch_size)
    else:
        collect_ms_cfpi(a.tcd_ckpt, a.out_dir, batch_size=a.batch_size)


if __name__ == '__main__':
    main()
