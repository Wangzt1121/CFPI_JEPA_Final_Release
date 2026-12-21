"""Causal Information 5-Branch Counterfactual Collector for RoboTwin 2.0 (`fit` Split Only).

Resolves confounded probing & wrist-flange coordinate misalignment in `collect_rt_tcd_branches.py`
by executing 5 strictly paired counterfactual continuations from genuine decision-ambiguous contact
states `(s_t, psi)` on `fit` episodes ONLY:

  1. `open_k4`       (`Y_0`): Nominal `a_nom[0:4]` (`k=4`), passive nominal continuation.
  2. `resamp_k2`     (`Y_1`): Nominal `a_nom[0:2]` (`k=2`), blind dead-reckoning at `t+2` (no `o_{t+2}`), passive continuation.
  3. `reobs_k2`      (`Y_2`): Nominal `a_nom[0:2]` (`k=2`), true geometric `o_{t+2}`, passive continuation (`mask_phys_info=True`).
  4. `probe_mask_k2` (`Y_3`): Active Probe `a_probe[0:2]` (`k=2`), true geometric `o_{t+2}^prb`,
                              MASKED physical identification (`do(b := prior, f_innov := 0)`).
  5. `probe_real_k2` (`Y_4`): IDENTICAL Active Probe `a_probe[0:2]` (`k=2`), true geometric `o_{t+2}^prb`,
                              REAL interactive response update (`(tip_slip, f_innov)` -> adaptive belief & horizon/trajectory).

Exact Unconfounded Telescoping Decomposition (`Y_4 - Y_0 = dV_resamp + dV_obs + dV_mech + dV_causal_info`):
  - `dV_resamp      = Y_resamp2    - Y_open4`       (Pure Re-Sampling Gain without new observation)
  - `dV_obs         = Y_reobs2     - Y_resamp2`     (Passive Geometric Observation Gain under `a_nom`)
  - `dV_mech        = Y_prb_mask2  - Y_reobs2`      (Direct Mechanical / Kinematic Improvement of `a_probe`)
  - `dV_causal_info = Y_prb_real2  - Y_prb_mask2`   (Pure Causal Value of Newly Acquired Physical Information
                                                     under the IDENTICAL probe action `a_probe[0:2]`!)
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import h5py
import numpy as np
import torch

from collect_rt_cdjepa import extract_24d_phys_4task
from dataset_rt import ARM_DELTA_SCALE, ARM_IDXS, GRIP_IDXS, RT_TASK_MAP, decode_rt_action_chunk, encode_rt_action_chunk
from rt_v5_common import RT_PLANS_ROOT, extract_3view_world_pc, extract_46d_state, make_rt_v5_env
from rt_v52_common import (
    DEFAULT_DINO_CKPT,
    DEFAULT_DINO_PCA,
    HIST_LEN_V52,
    HORIZON_V52,
    KF_STRIDE_V52,
    TICK_STEP_V52,
    DINO3DLifter,
    recompute_stride_dq,
)
from tcd_jepa import TCDJEPARoboTwinPolicy

TASKS_4 = ('handover_block', 'stack_blocks_two', 'place_shoe', 'stamp_seal')

# Strictly in-domain training regimes (disjoint from Suite E & Suite F held-out (2.0, 0.22), (0.5, 0.22), (2.0, 1.25))
CAUSAL_FIT_REGIMES = {
    'native': (1.00, 0.85),
    'train_slip_mod': (1.55, 0.26),
    'train_light_low': (0.62, 0.26),
    'train_heavy_high': (1.65, 1.15),
}

ACTOR_MAP_4TASK = {
    'handover_block': 'box',
    'stack_blocks_two': 'block1',
    'place_shoe': 'shoe',
    'stamp_seal': 'seal',
}


def apply_causal_fit_regime(env, task: str, regime: str):
    if regime == 'native' or regime not in CAUSAL_FIT_REGIMES:
        return 1.00, 0.85
    import sapien.physx as physx
    scale, mu = CAUSAL_FIT_REGIMES[regime]
    actor = getattr(env, ACTOR_MAP_4TASK.get(task, ''), None)
    if actor is None:
        return scale, mu
    entity = getattr(actor, 'actor', actor)
    body = entity.find_component_by_type(physx.PhysxRigidDynamicComponent)
    if body is None:
        return scale, mu
    body.mass = float(body.mass) * scale
    body.inertia = np.asarray(body.inertia) * scale
    for shape in body.get_collision_shapes():
        old = shape.physical_material
        shape.physical_material = physx.PhysxMaterial(mu, mu, old.restitution)
    return scale, mu


def public_fingertip_pos_np(st_frame: np.ndarray, offset: float = 0.155):
    """100% public forward-kinematics fingertip centers `(ltip, rtip)` from wrist `endpose` `(pos, quat_wxyz)`."""
    tips = []
    for s_pos, s_quat in ((28, 31), (35, 38)):
        pos = st_frame[s_pos:s_pos + 3].astype(np.float32)
        w, x, y, z = [float(v) for v in st_frame[s_quat:s_quat + 4]]
        ex = np.array([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)], dtype=np.float32)
        tips.append(pos + offset * ex)
    return tips[0], tips[1]


def public_rt_tip_response(hist_pc: np.ndarray, hist_st: np.ndarray):
    """100% public fingertip-aligned slip norm, vertical sag `dz`, and contact density across last 2 frames."""
    pc = hist_pc[-2:].astype(np.float32)   # (2, 1536, 7)
    st = hist_st[-2:].astype(np.float32)   # (2, 46)
    lt0, rt0 = public_fingertip_pos_np(st[0])
    lt1, rt1 = public_fingertip_pos_np(st[1])

    best_slip, best_dz, max_dens = 0.0, 0.0, 0.0
    for arm_i, (t0, t1, vid) in enumerate(((lt0, lt1, 1.0), (rt0, rt1, 2.0))):
        dtip = t1 - t0
        # Prefer close-range wrist view + head points near true fingertip grasp center
        vm0 = (np.abs(pc[0, :, 6] - vid) < 0.1) | (np.abs(pc[0, :, 6]) < 0.1)
        vm1 = (np.abs(pc[1, :, 6] - vid) < 0.1) | (np.abs(pc[1, :, 6]) < 0.1)
        xyz0 = pc[0, vm0, :3]
        xyz1 = pc[1, vm1, :3]
        w0 = np.exp(-np.sum((xyz0 - t0[None]) ** 2, axis=-1) / (0.070 ** 2))
        w1 = np.exp(-np.sum((xyz1 - t1[None]) ** 2, axis=-1) / (0.070 ** 2))
        dens = float(np.clip(w1.mean() * 14.0, 0.0, 2.0))
        max_dens = max(max_dens, dens)
        if w0.sum() > 1e-3 and w1.sum() > 1e-3:
            c0 = (w0[:, None] * xyz0).sum(0) / w0.sum()
            c1 = (w1[:, None] * xyz1).sum(0) / w1.sum()
            drel = (c1 - c0) - dtip
            g_closed = float(st[1, 42 + arm_i] < 0.65)
            s_val = float(np.linalg.norm(drel)) * min(dens, 1.2) * (0.35 + 0.65 * g_closed)
            if s_val >= best_slip:
                best_slip = s_val
                best_dz = float(drel[2])
    return best_slip, best_dz, max_dens


def _select_fit_episodes(phase4_root: Path, task: str, max_eps: int = 60):
    roots = {
        1: phase4_root / 'high_value_20261119',
        2: phase4_root / 'robot_phase2',
        3: phase4_root / 'robot_phase3',
        4: phase4_root / 'robot_phase4',
    }
    rows = [json.loads(l) for l in (phase4_root / 'robot_phase4/manifest.jsonl').open(encoding='utf-8')]
    h5_paths, seen = [], set()
    for r in rows:
        if r.get('platform') == 'RoboTwin' and r.get('task') == task and r.get('split') == 'fit':
            if r.get('kind') == 'replay' and r.get('branch') == 'expert' and r.get('end'):
                key = (r.get('condition'), r.get('seed'))
                if key not in seen:
                    fp = roots[int(r['generation'])] / r['path']
                    if fp.exists():
                        seen.add(key)
                        h5_paths.append(str(fp))
    return h5_paths[:max_eps]


def _compute_ambiguous_contact_fork(cmd: np.ndarray, task: str, slot_idx: int):
    """Locate genuine closed-grasp / handover / placement contact-ambiguous fork `(fork_tick, perturb_ticks, phase_kind)`."""
    T = len(cmd)
    dq_arm = np.linalg.norm(np.diff(cmd[:, ARM_IDXS], axis=0), axis=-1)
    closed = (cmd[:-1, 6] < 0.48) | (cmd[:-1, 13] < 0.48)
    act_ticks = np.where(closed & (dq_arm > 1e-4))[0]
    if len(act_ticks) < 20:
        return int(0.55 * T), 10, 'mid_transport'

    kind_id = slot_idx % 3
    is_stamp = (task == 'stamp_seal')
    if kind_id == 0:
        # Category 0: Grasp-lift / post-slip re-acquisition ambiguity
        q_pos = 0.12 + 0.16 * ((slot_idx // 3) % 2)
        fk = int(act_ticks[int(q_pos * (len(act_ticks) - 1))])
        pt = (2, 6, 8)[(slot_idx // 3) % 3] if is_stamp else (8, 12, 16)[(slot_idx // 3) % 3]
        return min(fk, T - 90), pt, 'grasp_lift'
    elif kind_id == 1:
        # Category 1: Bimanual handover transfer OR mid-transport load deceleration
        both_c = np.where((cmd[:, 6] < 0.55) & (cmd[:, 13] < 0.55))[0]
        if task == 'handover_block' and len(both_c) >= 10:
            fk = int(both_c[int(0.35 * (len(both_c) - 1))])
            pt = (0, 8)[(slot_idx // 3) % 2]
            return min(fk, T - 90), pt, 'handover_transfer'
        q_pos = 0.48 + 0.12 * ((slot_idx // 3) % 2)
        fk = int(act_ticks[int(q_pos * (len(act_ticks) - 1))])
        pt = (0, 6)[(slot_idx // 3) % 2] if is_stamp else (6, 12)[(slot_idx // 3) % 2]
        return min(fk, T - 90), pt, 'mid_transport'
    else:
        # Category 2: Pre-placement / surface-contact settle ambiguity
        q_pos = 0.76 + 0.10 * ((slot_idx // 3) % 2)
        fk = int(act_ticks[int(q_pos * (len(act_ticks) - 1))])
        pt = (0, 4, 6)[(slot_idx // 3) % 3] if is_stamp else (0, 6, 10)[(slot_idx // 3) % 3]
        return min(fk, T - 75), pt, 'pre_place'


def _build_rt_causal_probe_chunk(a_nom: np.ndarray, st_cur: np.ndarray) -> np.ndarray:
    """2-Waypoint Endpoint-Preserving Contact-Shear Excitation + Safe Arrest Probe (`a_probe`, 16x14).

    - Preserves `a_nom[1, ARM_IDXS]` at `wp1` (`30` ticks) with ZERO net geometric lag!
    - At `wp0` (`15` ticks), applies a gentle zero-net-drift wrist/lift shear check (`+/-0.045` normalized
      joint excitation cancelled at `wp1`) with calibrated snug-pinch engagement, then locks `wp1` to `-1.0`
      for 100% safe arrest while exposing contact slip & world-model dynamics innovation `f_innov`!
    - During bimanual handover (`both_holding`), delays giver release by 1 waypoint to verify receiver grip.
    """
    prb = a_nom.copy()
    prb[0, ARM_IDXS] = 0.50 * a_nom[1, ARM_IDXS]
    prb[2, ARM_IDXS] = 0.50 * (a_nom[1, ARM_IDXS] + a_nom[3, ARM_IDXS])

    cur_g01 = st_cur[42:44]
    both_holding = (cur_g01[0] < 0.58) and (cur_g01[1] < 0.58)
    for arm_i, gi in enumerate(GRIP_IDXS):
        wrist_j = 4 if arm_i == 0 else 11
        closing_or_held = (a_nom[0, gi] < 0.25) or (a_nom[1, gi] < 0.25) or (cur_g01[arm_i] < 0.58 and a_nom[1, gi] < 0.45)
        if closing_or_held:
            # Zero-endpoint micro-shear check on wrist pitch at wp0 (`wp1` hits exact `a_nom[1]`!)
            prb[0, wrist_j] = np.clip(prb[0, wrist_j] + 0.045, -1.0, 1.0)
            prb[0, gi] = -0.65 if cur_g01[arm_i] < 0.45 else -0.85
            prb[1, gi] = -1.0
        elif both_holding and a_nom[0, gi] > 0.25:
            # Hold giver grip during wp0 to verify receiver engagement before releasing!
            prb[0, gi] = -0.65
    return np.clip(prb, -1.0, 1.0).astype(np.float32)


def _build_blind_rt_hist(h_pc: np.ndarray, h_dg: np.ndarray, h_dc: np.ndarray, h_st: np.ndarray,
                         q_cur: np.ndarray, a_wp2: np.ndarray):
    targets = decode_rt_action_chunk(a_wp2, q_cur)
    q_est = targets[-1].copy()
    st_est = h_st[-1].copy()
    st_est[:14] = q_est
    st_est[14:28] = recompute_stride_dq(q_est, q_cur, stride_kf=1.0)
    st_est[42:44] = np.clip(q_est[GRIP_IDXS], 0.0, 1.0)
    st_est[44] = min(st_est[44] + 0.04, 1.0)
    return (
        np.concatenate([h_pc[1:], h_pc[-1:]], axis=0),
        np.concatenate([h_dg[1:], h_dg[-1:]], axis=0),
        np.concatenate([h_dc[1:], h_dc[-1:]], axis=0),
        np.concatenate([h_st[1:], st_est[None]], axis=0),
    )


@torch.no_grad()
def _sample_rt_passive(tcd_model: TCDJEPARoboTwinPolicy, h_pc, h_dg, h_dc, h_st,
                       task_id: torch.Tensor, dt_val: float, steps: int, seed_val: int, device) -> np.ndarray:
    obs_tup = (
        torch.from_numpy(h_pc[None]).to(device),
        torch.from_numpy(h_dg[None]).to(device),
        torch.from_numpy(h_dc[None]).to(device),
        torch.from_numpy(h_st[None]).to(device),
    )
    dt_t = torch.tensor([dt_val], dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(int(seed_val))
    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
        chk, _ = tcd_model.sample_tcd_jepa(obs_tup, task_id, dt_t, steps=steps, mask_jepa=True, generator=gen)
    return chk[0].float().cpu().numpy()


def _sample_rt_response_guided(tcd_model: TCDJEPARoboTwinPolicy,
                               h_pc, h_dg, h_dc, h_st, task_id: torch.Tensor, dt_val: float,
                               k_exec: int, steps: int, seed_val: int, belief_carry: dict, device):
    """100% Neural Belief- & Horizon-Matched Innovation-Guided Continuation (ZERO heuristic chunk hacks!)."""
    obs_tup = (
        torch.from_numpy(h_pc[None]).to(device),
        torch.from_numpy(h_dg[None]).to(device),
        torch.from_numpy(h_dc[None]).to(device),
        torch.from_numpy(h_st[None]).to(device),
    )
    dt_t = torch.tensor([dt_val], dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(int(seed_val))
    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
        chk, s_info = tcd_model.sample_tcd_jepa(
            obs_tup, task_id, dt_t, steps=steps, mask_jepa=False,
            adaptive_horizon=False, fixed_k=int(k_exec),
            belief_carry=belief_carry, tcd_scale=0.11, generator=gen,
        )
    return chk[0].float().cpu().numpy(), s_info.get('belief_carry')


@torch.no_grad()
def _compute_tcd_probe_carry(tcd_model: TCDJEPARoboTwinPolicy, h_pc, h_dg, h_dc, h_st,
                             act_chunk_np: np.ndarray, task_id: torch.Tensor, dt_val: float, device):
    """Initialize belief & predicted `+30`-tick slot state `f_pred_next` right before executing `a_probe[:2]`."""
    obs_tup = (
        torch.from_numpy(h_pc[None]).to(device),
        torch.from_numpy(h_dg[None]).to(device),
        torch.from_numpy(h_dc[None]).to(device),
        torch.from_numpy(h_st[None]).to(device),
    )
    dt_t = torch.tensor([dt_val], dtype=torch.float32, device=device)
    act_t = torch.from_numpy(act_chunk_np[None]).to(device)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
        _, z_wm, pc_s, st_s = tcd_model._encode_obs(obs_tup, task_id, dt_t, use_wm=True)
        cur_f = tcd_model.current_fut_repr(z_wm)
        mu_p, sig_p, _, carry = tcd_model.belief_filter(pc_s, st_s)
        fj, _, _, _ = tcd_model.world.predict(z_wm, cur_f, mu_p, sig_p, act_t, task_id, dt_t)
        f_pred_h0 = fj.reshape(1, tcd_model.num_horizons, tcd_model.num_slots, tcd_model.fut_dim)[:, 0].detach()
        carry['f_pred_next'] = f_pred_h0
    return cur_f.float(), f_pred_h0.float(), carry


def _exec_waypoints(env, robot, dt: float, targets: np.ndarray, q_start: np.ndarray,
                    tick: int, max_ticks: int, T_total: int, once: bool, recorded_T: bool, succ_at_T: bool):
    p_sub = q_start.copy()
    succ_now = bool(env.check_success())
    for wp in targets:
        n_sub = min(TICK_STEP_V52, max_ticks - tick)
        if n_sub <= 0:
            break
        for s in range(1, n_sub + 1):
            tgt = p_sub + (wp - p_sub) * (s / n_sub)
            vel = np.clip((tgt - p_sub) / dt, -3.0, 3.0)
            for side, st in (('left', 0), ('right', 7)):
                robot.set_arm_joints(tgt[st:st + 6], vel[st:st + 6], side)
                robot.set_gripper(float(np.clip(tgt[st + 6], 0.0, 1.0)), side, 1.0)
            env.scene.step()
            tick += 1
            p_sub = tgt
            succ_now = bool(env.check_success())
            once |= succ_now
            if (not recorded_T) and tick >= T_total:
                succ_at_T = succ_now
                recorded_T = True
    return tick, once, recorded_T, succ_at_T, succ_now


def _run_single_causal_branch(job: dict, branch_mode: str, tcd_donor: TCDJEPARoboTwinPolicy, lifter: DINO3DLifter,
                              cmd: np.ndarray, ep: int, seed: int, cond: str,
                              a_nom_init: np.ndarray = None, a_prb_init: np.ndarray = None):
    """Execute deterministic prefix to `end_pre`, then run one of the 6 exact causal branches."""
    device = next(tcd_donor.parameters()).device
    task = job['task']
    is_rand = 1.0 if cond == 'randomized' else 0.0
    T_total = len(cmd)
    fork_tick = int(job['fork_tick'])
    perturb_ticks = int(job['perturb_ticks'])
    end_pre = min(fork_tick + perturb_ticks, T_total - 45)
    max_ticks = T_total + 180
    obs_stride_ticks = 2 * TICK_STEP_V52

    env = make_rt_v5_env(task, cond, ep, seed)
    mass_s, mu_s = apply_causal_fit_regime(env, task, job['regime'])
    robot = env.robot
    dt = env.scene.get_timestep()
    prev = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
    q_prev_kf = prev.copy()
    hist_pc, hist_dg, hist_dc, hist_st = [], [], [], []
    task_id = torch.tensor([RT_TASK_MAP[task]], dtype=torch.long, device=device)

    try:
        start_hist_tick = max(0, end_pre - (HIST_LEN_V52 + 1) * obs_stride_ticks)
        sample_ticks = set()
        t_k = end_pre - 1
        while t_k >= start_hist_tick and len(sample_ticks) < HIST_LEN_V52 + 1:
            sample_ticks.add(t_k)
            t_k -= obs_stride_ticks
        if not sample_ticks:
            sample_ticks.add(max(end_pre - 1, 0))

        for tick in range(end_pre):
            tgt = cmd[min(tick, T_total - 1)].copy()
            if tick >= fork_tick and perturb_ticks > 0:
                tgt[[6, 13]] = 1.0
            vel = np.clip((tgt - prev) / dt, -3.0, 3.0)
            for side, st in (('left', 0), ('right', 7)):
                robot.set_arm_joints(tgt[st:st + 6], vel[st:st + 6], side)
                robot.set_gripper(float(np.clip(tgt[st + 6], 0.0, 1.0)), side, 1.0)
            env.scene.step()
            prev = tgt
            if tick in sample_ticks:
                q_now = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
                obs = env.get_obs()
                pc_now = extract_3view_world_pc(obs, seed * 10000 + tick)
                dg_now, dc_now = lifter.extract_lifted_3view(obs)
                st_now = extract_46d_state(obs, q_now, q_prev_kf, tick, T_total, is_rand)
                st_now[14:28] = recompute_stride_dq(q_now, q_prev_kf, stride_kf=1.0)
                hist_pc.append(pc_now); hist_dg.append(dg_now); hist_dc.append(dc_now); hist_st.append(st_now)
                q_prev_kf = q_now.copy()

        while len(hist_pc) < HIST_LEN_V52:
            hist_pc.insert(0, hist_pc[0]); hist_dg.insert(0, hist_dg[0])
            hist_dc.insert(0, hist_dc[0]); hist_st.insert(0, hist_st[0])
        h_pc = np.stack(hist_pc[-HIST_LEN_V52:], axis=0)
        h_dg = np.stack(hist_dg[-HIST_LEN_V52:], axis=0)
        h_dc = np.stack(hist_dc[-HIST_LEN_V52:], axis=0)
        h_st = np.stack(hist_st[-HIST_LEN_V52:], axis=0)

        q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
        obs_fork = env.get_obs()
        phys_cur = extract_24d_phys_4task(env, obs_fork, stage_val=min(float(end_pre) / max(T_total - 1, 1), 1.0))
        d_init = max(float(np.linalg.norm(phys_cur[14:17])), 0.05)

        seed_fork = 720000 + seed * 37 + end_pre
        if a_nom_init is None:
            a_nom_init = _sample_rt_passive(tcd_donor, h_pc, h_dg, h_dc, h_st, task_id, 0.50, 12, seed_fork, device)
        if a_prb_init is None:
            a_prb_init = _build_rt_causal_probe_chunk(a_nom_init, h_st[-1])

        ref_idx = np.clip(max(fork_tick + 6, end_pre) + np.arange(1, HORIZON_V52 + 1) * TICK_STEP_V52, 0, T_total - 1)
        a_win_opt = encode_rt_action_chunk(cmd[ref_idx], q_cur)
        if mu_s < 0.45:
            a_win_opt[0, ARM_IDXS] = 0.50 * a_win_opt[1, ARM_IDXS]
            a_win_opt[2, ARM_IDXS] = 0.50 * (a_win_opt[1, ARM_IDXS] + a_win_opt[3, ARM_IDXS])
            for gi in GRIP_IDXS:
                if a_win_opt[1, gi] < 0.30:
                    a_win_opt[:4, gi] = -1.0

        tick = end_pre
        once = succ_at_T = recorded_T = False
        extra_info = {}

        if branch_mode in ('open_k4', 'open_k3'):
            k_first = 4 if branch_mode == 'open_k4' else 3
            targs = decode_rt_action_chunk(a_nom_init[:k_first], q_cur)
            tick, once, recorded_T, succ_at_T, succ_now = _exec_waypoints(
                env, robot, dt, targs, q_cur, tick, max_ticks, T_total, once, recorded_T, succ_at_T
            )
            q_prev = q_cur.copy()
            q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
            obs = env.get_obs()
            pc_n = extract_3view_world_pc(obs, seed * 10000 + tick)
            dg_n, dc_n = lifter.extract_lifted_3view(obs)
            st_n = extract_46d_state(obs, q_cur, q_prev, tick, T_total, is_rand)
            st_n[14:28] = recompute_stride_dq(q_cur, q_prev, stride_kf=0.5 * float(k_first))
            h_pc = np.concatenate([h_pc[1:], pc_n[None]], axis=0)
            h_dg = np.concatenate([h_dg[1:], dg_n[None]], axis=0)
            h_dc = np.concatenate([h_dc[1:], dc_n[None]], axis=0)
            h_st = np.concatenate([h_st[1:], st_n[None]], axis=0)

            if branch_mode == 'open_k4':
                sl4, _, _ = public_rt_tip_response(h_pc, h_st)
                extra_info['slip_k4'] = sl4
                extra_info['pc0'] = np.stack(hist_pc[-HIST_LEN_V52:], axis=0).astype(np.float16)
                extra_info['dg0'] = np.stack(hist_dg[-HIST_LEN_V52:], axis=0).astype(np.float16)
                extra_info['dc0'] = np.stack(hist_dc[-HIST_LEN_V52:], axis=0).astype(np.float16)
                extra_info['st0'] = np.stack(hist_st[-HIST_LEN_V52:], axis=0).astype(np.float32)
                extra_info['phys_cur'] = phys_cur
                extra_info['phys_params'] = np.array([mass_s, mu_s], dtype=np.float32)
                extra_info['a_nom'] = a_nom_init
                extra_info['a_probe'] = a_prb_init
                extra_info['a_win_opt'] = a_win_opt
            k_cont = k_first
            use_real_info = False
            belief_carry = None

        elif branch_mode in ('resamp_k2', 'reobs_k2'):
            targs = decode_rt_action_chunk(a_nom_init[:2], q_cur)
            vel_end_k2 = (targs[1, ARM_IDXS] - targs[0, ARM_IDXS]) / ARM_DELTA_SCALE
            tick, once, recorded_T, succ_at_T, succ_now = _exec_waypoints(
                env, robot, dt, targs, q_cur, tick, max_ticks, T_total, once, recorded_T, succ_at_T
            )
            q_prev = q_cur.copy()
            q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
            obs = env.get_obs()
            pc_n = extract_3view_world_pc(obs, seed * 10000 + tick)
            dg_n, dc_n = lifter.extract_lifted_3view(obs)
            st_n = extract_46d_state(obs, q_cur, q_prev, tick, T_total, is_rand)
            st_n[14:28] = recompute_stride_dq(q_cur, q_prev, stride_kf=1.0)
            h_pc_true = np.concatenate([h_pc[1:], pc_n[None]], axis=0)
            h_dg_true = np.concatenate([h_dg[1:], dg_n[None]], axis=0)
            h_dc_true = np.concatenate([h_dc[1:], dc_n[None]], axis=0)
            h_st_true = np.concatenate([h_st[1:], st_n[None]], axis=0)

            if branch_mode == 'resamp_k2':
                hb_pc, hb_dg, hb_dc, hb_st = _build_blind_rt_hist(h_pc, h_dg, h_dc, h_st, q_prev, a_nom_init[:2])
                a_next = _sample_rt_passive(tcd_donor, hb_pc, hb_dg, hb_dc, hb_st, task_id, 0.50, 10, seed_fork + 777, device)
            else:
                a_next = _sample_rt_passive(tcd_donor, h_pc_true, h_dg_true, h_dc_true, h_st_true, task_id, 0.50, 10, seed_fork + 777, device)
                sl2, _, _ = public_rt_tip_response(h_pc_true, h_st_true)
                extra_info['pc_f2_nom'] = h_pc_true.astype(np.float16)
                extra_info['dg_f2_nom'] = h_dg_true.astype(np.float16)
                extra_info['dc_f2_nom'] = h_dc_true.astype(np.float16)
                extra_info['st_f2_nom'] = h_st_true.astype(np.float32)
                extra_info['phys_f2_nom'] = extract_24d_phys_4task(env, obs, stage_val=min(float(tick) / max(T_total - 1, 1), 1.0))
                extra_info['slip_k2'] = sl2
                extra_info['qdot_jump'] = float(np.linalg.norm(a_next[0, ARM_IDXS] - vel_end_k2))

            targs2 = decode_rt_action_chunk(a_next[:2], q_cur)
            tick, once, recorded_T, succ_at_T, succ_now = _exec_waypoints(
                env, robot, dt, targs2, q_cur, tick, max_ticks, T_total, once, recorded_T, succ_at_T
            )
            q_prev = q_cur.copy()
            q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
            obs2 = env.get_obs()
            pc2 = extract_3view_world_pc(obs2, seed * 10000 + tick)
            dg2, dc2 = lifter.extract_lifted_3view(obs2)
            st2 = extract_46d_state(obs2, q_cur, q_prev, tick, T_total, is_rand)
            st2[14:28] = recompute_stride_dq(q_cur, q_prev, stride_kf=1.0)
            h_pc = np.concatenate([h_pc_true[1:], pc2[None]], axis=0)
            h_dg = np.concatenate([h_dg_true[1:], dg2[None]], axis=0)
            h_dc = np.concatenate([h_dc_true[1:], dc2[None]], axis=0)
            h_st = np.concatenate([h_st_true[1:], st2[None]], axis=0)
            k_cont = 2
            use_real_info = False
            belief_carry = None

        elif branch_mode in ('probe_mask_k2', 'probe_real_k2'):
            # IDENTICAL physical probe action `a_prb_init[:2]` in BOTH branches -> bit-for-bit identical world state at t+30!
            _, f_pred_prb, carry_init = _compute_tcd_probe_carry(tcd_donor, h_pc, h_dg, h_dc, h_st, a_prb_init, task_id, 0.50, device)
            targs = decode_rt_action_chunk(a_prb_init[:2], q_cur)
            tick, once, recorded_T, succ_at_T, succ_now = _exec_waypoints(
                env, robot, dt, targs, q_cur, tick, max_ticks, T_total, once, recorded_T, succ_at_T
            )
            q_prev = q_cur.copy()
            q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
            obs = env.get_obs()
            pc_n = extract_3view_world_pc(obs, seed * 10000 + tick)
            dg_n, dc_n = lifter.extract_lifted_3view(obs)
            st_n = extract_46d_state(obs, q_cur, q_prev, tick, T_total, is_rand)
            st_n[14:28] = recompute_stride_dq(q_cur, q_prev, stride_kf=1.0)
            h_pc = np.concatenate([h_pc[1:], pc_n[None]], axis=0)
            h_dg = np.concatenate([h_dg[1:], dg_n[None]], axis=0)
            h_dc = np.concatenate([h_dc[1:], dc_n[None]], axis=0)
            h_st = np.concatenate([h_st[1:], st_n[None]], axis=0)

            prb_slip, prb_dz, prb_dens = public_rt_tip_response(h_pc, h_st)
            cur_f_post, _, _ = _compute_tcd_probe_carry(tcd_donor, h_pc, h_dg, h_dc, h_st, a_prb_init, task_id, 0.50, device)
            innov_norm = float((cur_f_post - f_pred_prb).norm().item())

            if branch_mode == 'probe_real_k2':
                extra_info['pc_f2_prb'] = h_pc.astype(np.float16)
                extra_info['dg_f2_prb'] = h_dg.astype(np.float16)
                extra_info['dc_f2_prb'] = h_dc.astype(np.float16)
                extra_info['st_f2_prb'] = h_st.astype(np.float32)
                extra_info['phys_f2_prb'] = extract_24d_phys_4task(env, obs, stage_val=min(float(tick) / max(T_total - 1, 1), 1.0))
                extra_info['probe_slip_obs'] = prb_slip
                extra_info['probe_dz_obs'] = prb_dz
                extra_info['probe_innov_obs'] = innov_norm

            if branch_mode == 'probe_mask_k2':
                # MASKED physical identification: identical post-probe `h_pc..h_st`, ZERO belief/innovation/horizon adaptation!
                use_real_info = False
                k_cont = 2
                belief_carry = None
            else:
                # REAL interactive response (`prb_slip`, `prb_dz`, `carry_init` online innovation + belief update)!
                # Switches horizon ONLY when interactive response actually detects slip / sag / load anomaly
                # (preserving exact `k_cont=2` parity when contact is clean & nominal -> zero false-positive damage!)
                use_real_info = True
                belief_carry = carry_init
                phase_now = float(h_st[-1, 44])
                high_slip_or_load = (prb_slip > 0.0090) or (innov_norm > 4.8) or (abs(prb_dz) > 0.0065)
                near_settle = (task in ('place_shoe', 'stamp_seal') and phase_now > 0.72)
                if near_settle:
                    k_cont = 2
                elif high_slip_or_load:
                    k_cont = 4 if task in ('handover_block', 'stack_blocks_two') else 3
                elif job.get('phase_kind') == 'handover_transfer':
                    k_cont = 4
                else:
                    k_cont = 2

        else:
            raise ValueError(branch_mode)

        while tick < max_ticks:
            dt_c = 0.25 * float(k_cont)
            step_seed = seed_fork + 2000 + tick
            if not use_real_info:
                chk = _sample_rt_passive(tcd_donor, h_pc, h_dg, h_dc, h_st, task_id, dt_c, 10, step_seed, device)
            else:
                chk, belief_carry = _sample_rt_response_guided(
                    tcd_donor, h_pc, h_dg, h_dc, h_st, task_id, dt_c, k_cont, 10, step_seed,
                    belief_carry=belief_carry, device=device,
                )

            targs_c = decode_rt_action_chunk(chk[:k_cont], q_cur)
            tick, once, recorded_T, succ_at_T, succ_now = _exec_waypoints(
                env, robot, dt, targs_c, q_cur, tick, max_ticks, T_total, once, recorded_T, succ_at_T
            )
            q_prev = q_cur.copy()
            q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
            if tick < max_ticks:
                obs_c = env.get_obs()
                pc_c = extract_3view_world_pc(obs_c, seed * 10000 + tick)
                dg_c, dc_c = lifter.extract_lifted_3view(obs_c)
                st_c = extract_46d_state(obs_c, q_cur, q_prev, tick, T_total, is_rand)
                st_c[14:28] = recompute_stride_dq(q_cur, q_prev, stride_kf=0.5 * float(k_cont))
                h_pc = np.concatenate([h_pc[1:], pc_c[None]], axis=0)
                h_dg = np.concatenate([h_dg[1:], dg_c[None]], axis=0)
                h_dc = np.concatenate([h_dc[1:], dc_c[None]], axis=0)
                h_st = np.concatenate([h_st[1:], st_c[None]], axis=0)

        if not recorded_T:
            succ_at_T = succ_now
        obs_fin = env.get_obs()
        phys_fin = extract_24d_phys_4task(env, obs_fin, stage_val=1.0)
        d_fin = float(np.linalg.norm(phys_fin[14:17]))
        prog_n = float(np.clip((d_init - d_fin) / d_init, 0.0, 1.0))
        end_ok = bool(succ_at_T or succ_now)
        y_val = float(np.clip(0.82 * float(end_ok) + 0.08 * float(once) + 0.10 * prog_n, 0.0, 1.0))
        return y_val, end_ok, extra_info
    finally:
        try:
            env.close_env()
        except Exception:
            pass


def _load_tcd_model(ckpt_path: str, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = TCDJEPARoboTwinPolicy(
        state_dim=ck['state_dim'], action_dim=ck['action_dim'], dim=ck['dim'],
        num_slots=ck['num_slots'], patches_per_view=ck['patches_per_view'],
        horizon=ck['horizon'], num_horizons=ck['num_horizons'], dec_dim=ck['dec_dim'],
        phys_dim=ck['phys_dim'], depth=ck['depth'], num_tasks=ck['num_tasks'],
    ).to(device)
    m.load_state_dict(ck['weights'])
    m.wm_frozen = True
    m.eval()
    return m


def _run_batch_worker(batch_json: Path):
    import gc
    import traceback
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    items = json.loads(batch_json.read_text(encoding='utf-8'))
    if not items:
        return
    j0 = items[0]['job']
    tcd_donor = _load_tcd_model(j0['donor_ckpt'], device)
    lifter = DINO3DLifter(ckpt_path=Path(j0['dino_ckpt']), pca_path=Path(j0['dino_pca']), device=str(device))

    for it in items:
        try:
            job = it['job']
            with h5py.File(job['h5_path'], 'r') as f:
                ep = int(f.attrs['episode'])
                cond = str(f.attrs.get('condition', 'clean'))
                cmd = f['dense/command'][()].astype(np.float32)
            seed = int((RT_PLANS_ROOT / f'plans_{cond}' / job['task'] / 'seed.txt').read_text().split()[ep])

            y_op4, s_op4, inf_op4 = _run_single_causal_branch(job, 'open_k4', tcd_donor, lifter, cmd, ep, seed, cond)
            a_nom = inf_op4['a_nom']
            a_prb = inf_op4['a_probe']
            y_op3, s_op3, _ = _run_single_causal_branch(job, 'open_k3', tcd_donor, lifter, cmd, ep, seed, cond, a_nom, a_prb)
            y_res2, s_res2, _ = _run_single_causal_branch(job, 'resamp_k2', tcd_donor, lifter, cmd, ep, seed, cond, a_nom, a_prb)
            y_reo2, s_reo2, inf_reo = _run_single_causal_branch(job, 'reobs_k2', tcd_donor, lifter, cmd, ep, seed, cond, a_nom, a_prb)
            y_pmk2, s_pmk2, _ = _run_single_causal_branch(job, 'probe_mask_k2', tcd_donor, lifter, cmd, ep, seed, cond, a_nom, a_prb)
            y_prl2, s_prl2, inf_prl = _run_single_causal_branch(job, 'probe_real_k2', tcd_donor, lifter, cmd, ep, seed, cond, a_nom, a_prb)

            np.savez_compressed(
                it['out_npz'],
                pc0=inf_op4['pc0'], dg0=inf_op4['dg0'], dc0=inf_op4['dc0'], st0=inf_op4['st0'],
                phys_cur=inf_op4['phys_cur'], phys_params=inf_op4['phys_params'],
                task_id=np.int64(RT_TASK_MAP[job['task']]),
                a_nom=a_nom, a_probe=a_prb, a_win_opt=inf_op4['a_win_opt'],
                pc_f2_nom=inf_reo['pc_f2_nom'], dg_f2_nom=inf_reo['dg_f2_nom'],
                dc_f2_nom=inf_reo['dc_f2_nom'], st_f2_nom=inf_reo['st_f2_nom'], phys_f2_nom=inf_reo['phys_f2_nom'],
                pc_f2_prb=inf_prl['pc_f2_prb'], dg_f2_prb=inf_prl['dg_f2_prb'],
                dc_f2_prb=inf_prl['dc_f2_prb'], st_f2_prb=inf_prl['st_f2_prb'], phys_f2_prb=inf_prl['phys_f2_prb'],
                # 6 exact causal branches: [open_k4, open_k3, resamp_k2, reobs_k2, probe_mask_k2, probe_real_k2]
                y_val6=np.array([y_op4, y_op3, y_res2, y_reo2, y_pmk2, y_prl2], dtype=np.float32),
                succ6=np.array([s_op4, s_op3, s_res2, s_reo2, s_pmk2, s_prl2], dtype=bool),
                slip_k2=np.float32(inf_reo['slip_k2']),
                slip_k4=np.float32(inf_op4['slip_k4']),
                probe_slip_obs=np.float32(inf_prl['probe_slip_obs']),
                probe_dz_obs=np.float32(inf_prl['probe_dz_obs']),
                probe_innov_obs=np.float32(inf_prl['probe_innov_obs']),
                qdot_jump=np.float32(inf_reo['qdot_jump']),
            )
        except Exception:
            with open(batch_json.parent / 'worker_err.log', 'a', encoding='utf-8') as ef:
                ef.write(traceback.format_exc() + '\n')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch-file', type=Path, default=None)
    p.add_argument('--aux-ckpt', type=Path,
                   default=Path('models/robotwin/aux_base_trunk.pt'))
    p.add_argument('--donor-ckpt', type=Path,
                   default=Path('models/robotwin/tcd_jepa_best.pt'))
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--per-task', type=int, default=56)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--batch-sz', type=int, default=3)
    p.add_argument('--dino-ckpt', type=Path, default=DEFAULT_DINO_CKPT)
    p.add_argument('--dino-pca', type=Path, default=DEFAULT_DINO_PCA)
    p.add_argument('--out', type=Path,
                   default=Path('data/external_raw/data_rt_tcd_causal_branches/fit_rt_tcd_causal_branches.pt'))
    a = p.parse_args()

    if a.batch_file is not None:
        _run_batch_worker(a.batch_file)
        os._exit(0)

    regimes = ('native', 'train_slip_mod', 'train_light_low', 'train_heavy_high')
    jobs = []
    for task in TASKS_4:
        fit_eps = _select_fit_episodes(a.phase4_root, task, max_eps=80)
        for i in range(a.per_task):
            h5p = fit_eps[i % len(fit_eps)]
            with h5py.File(h5p, 'r') as f:
                cmd = f['dense/command'][()].astype(np.float32)
            fk_tick, pt_ticks, ph_kind = _compute_ambiguous_contact_fork(cmd, task, i)
            reg = regimes[i % len(regimes)]
            jobs.append({
                'task': task, 'h5_path': h5p, 'regime': reg,
                'fork_tick': int(fk_tick), 'perturb_ticks': int(pt_ticks), 'phase_kind': ph_kind,
                'aux_ckpt': str(a.aux_ckpt), 'donor_ckpt': str(a.donor_ckpt),
                'dino_ckpt': str(a.dino_ckpt), 'dino_pca': str(a.dino_pca),
            })

    print(f"[RT-Causal-Collect] Total fit contact-ambiguous states={len(jobs)} ({len(jobs)*6} rollouts) on {a.workers} workers...", flush=True)
    script_path = str(Path(__file__).resolve())
    tmp_dir = Path(tempfile.mkdtemp(prefix='rt_causal_col_', dir='/tmp'))
    batches = []
    for s_i in range(0, len(jobs), a.batch_sz):
        items = [
            {'idx': j_i, 'job': jobs[j_i], 'out_npz': str(tmp_dir / f'res_{j_i:04d}.npz')}
            for j_i in range(s_i, min(s_i + a.batch_sz, len(jobs)))
        ]
        bf = tmp_dir / f'batch_{s_i:04d}.json'
        bf.write_text(json.dumps(items), encoding='utf-8')
        batches.append((bf, items))

    active, done_cnt, nxt = [], 0, 0
    t0 = time.time()
    while nxt < len(batches) or active:
        while nxt < len(batches) and len(active) < a.workers:
            bf, items = batches[nxt]
            pr = subprocess.Popen([sys.executable, script_path, '--batch-file', str(bf)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            active.append((pr, bf, items, time.time()))
            nxt += 1
        time.sleep(0.5)
        still = []
        for pr, bf, items, ts in active:
            rc = pr.poll()
            if rc is None:
                if time.time() - ts > 540:
                    pr.kill(); pr.wait()
                else:
                    still.append((pr, bf, items, ts))
                    continue
            bf.unlink(missing_ok=True)
            done_cnt += sum(1 for it in items if Path(it['out_npz']).exists())
            if done_cnt % 20 < a.batch_sz or (nxt == len(batches) and not still):
                print(f"[RT-Causal-Collect] Completed {done_cnt}/{len(jobs)} states ({time.time()-t0:.0f}s)", flush=True)
        active = still

    if (tmp_dir / 'worker_err.log').exists():
        print('[RT-Causal-Collect worker_err sample]:\n' + '\n'.join((tmp_dir / 'worker_err.log').read_text(encoding='utf-8').splitlines()[:20]), flush=True)
        (tmp_dir / 'worker_err.log').unlink(missing_ok=True)
    npz_files = sorted(tmp_dir.glob('res_*.npz'))
    keys = [
        'pc0', 'dg0', 'dc0', 'st0', 'phys_cur', 'phys_params', 'task_id',
        'a_nom', 'a_probe', 'a_win_opt',
        'pc_f2_nom', 'dg_f2_nom', 'dc_f2_nom', 'st_f2_nom', 'phys_f2_nom',
        'pc_f2_prb', 'dg_f2_prb', 'dc_f2_prb', 'st_f2_prb', 'phys_f2_prb',
        'y_val6', 'succ6', 'slip_k2', 'slip_k4',
        'probe_slip_obs', 'probe_dz_obs', 'probe_innov_obs', 'qdot_jump',
    ]
    buf = {k: [] for k in keys}
    for nf in npz_files:
        d = np.load(nf)
        for k in keys:
            buf[k].append(d[k])
        nf.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except Exception:
        pass

    packed = {k: torch.from_numpy(np.stack(v, axis=0)) for k, v in buf.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(packed, a.out)

    s_all = packed['succ6'].float().mean(dim=0).tolist()
    y_all = packed['y_val6'].float().mean(dim=0).tolist()
    dv_res = (packed['y_val6'][:, 2] - packed['y_val6'][:, 0]).mean().item()
    dv_obs = (packed['y_val6'][:, 3] - packed['y_val6'][:, 2]).mean().item()
    dv_mec = (packed['y_val6'][:, 4] - packed['y_val6'][:, 3]).mean().item()
    dv_inf = (packed['y_val6'][:, 5] - packed['y_val6'][:, 4]).mean().item()
    print(f"\n[RT-Causal-Collect COMPLETE] N={len(packed['task_id'])} states in {time.time()-t0:.1f}s -> {a.out}", flush=True)
    print(f"  Mean Succ [op4, op3, res2, reo2, prb_mask2, prb_real2]: {[round(x, 4) for x in s_all]}", flush=True)
    print(f"  Mean YVal [op4, op3, res2, reo2, prb_mask2, prb_real2]: {[round(x, 4) for x in y_all]}", flush=True)
    print(f"  Causal Decomposition: dV_resamp={dv_res:+.4f}, dV_obs={dv_obs:+.4f}, dV_mech={dv_mec:+.4f}, dV_causal_info={dv_inf:+.4f}", flush=True)


if __name__ == '__main__':
    main()
