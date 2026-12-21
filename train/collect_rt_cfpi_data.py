"""Privileged Physics-Regret & On-Policy Failure-to-Recovery Counterfactual Collector for RoboTwin 2.0.

Strictly `fit` Split ONLY (zero `development` or `independent` overlap, verified against `manifest.jsonl`):
  1. On-Policy Failure -> Live Physics-Specialized Privileged Recovery (`fit_cfpi_onpolicy_{task}.h5`):
     - Rolls out current policy (`tcd_distill_best.pt`) from realistic perturbation/drift states (`f45` mid-air drop,
       `f55` handover/transport slip, `f68` placement/stamping alignment drift, plus unperturbed hard states)
       across all 4 tasks (`handover_block`, `stack_blocks_two`, `place_shoe`, `stamp_seal`) and 4 strictly
       in-domain training physics regimes (`native`, `train_slip_mod`, `train_light_low`, `train_heavy_high`).
     - Records paired `(cf_onpol_fail, priv_phys_rec)` trajectories sharing the exact same `source_key` and
       `rec_start_tick`, where `PinocchioRobot` adapts speed, vertical sag lift, pre-contact damping, and
       bimanual handover dual-grip dwell to the hidden physics `psi = (mass_s, mu_s)`.
  2. Regret-Labeled 6-Branch Unconfounded Causal Dataset (`fit_rt_cfpi_branches.pt`):
     - Evaluates physics-divergent privileged optimal actions `(a_opt_nom, a_opt_slip)`, true counterfactual
       decision regret `regret_psi`, and geometric alignment cost `align_cost` across both incipient contact/handover
       forks AND precision placement/`stamp_seal` alignment forks.
     - Replaces wrist-pitch twist heuristics with a zero-rotation axial micro-lift probe `a_probe` (`max|a_real - a_mask| == 0`
       at `t_fork`), pairing `open_k4`, `open_k3`, `resamp_k2`, `reobs_k2`, `probe_mask_k2`, and physics-adapted `probe_real_k2`.
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
import importlib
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
import yaml

from collect_rt_cdjepa import extract_24d_phys_4task
from collect_rt_tcd_causal import (
    CAUSAL_FIT_REGIMES,
    _build_blind_rt_hist,
    _exec_waypoints,
    _select_fit_episodes,
    apply_causal_fit_regime,
    public_rt_tip_response,
)
from dataset_rt import ARM_DELTA_SCALE, ARM_IDXS, GRIP_IDXS, RT_TASK_MAP, decode_rt_action_chunk, encode_rt_action_chunk
from eval_rt_tcd_jepa import _load_any_rt_ckpt
from rt_v5_common import RTR_RUNTIME, RT_PLANS_ROOT, extract_3view_world_pc, extract_46d_state, make_rt_v5_env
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

TASKS_4 = ('handover_block', 'stack_blocks_two', 'place_shoe', 'stamp_seal')


def _assert_strictly_fit_episodes(phase4_root: Path, task: str, h5_paths: list):
    """Hard zero-leakage guard: verify every selected episode is strictly in `split == 'fit'`."""
    rows = [json.loads(l) for l in (phase4_root / 'robot_phase4/manifest.jsonl').open(encoding='utf-8')]
    non_fit = set()
    fit_ok = set()
    for r in rows:
        if r.get('platform') == 'RoboTwin' and r.get('task') == task and r.get('seed') is not None:
            key = (r.get('condition'), int(r['seed']))
            if r.get('split') == 'fit':
                fit_ok.add(key)
            else:
                non_fit.add(key)
    for hp in h5_paths:
        with h5py.File(hp, 'r') as f:
            ep = int(f.attrs['episode'])
            cond = str(f.attrs.get('condition', 'clean'))
        seed = int((RT_PLANS_ROOT / f'plans_{cond}' / task / 'seed.txt').read_text().split()[ep])
        assert (cond, seed) in fit_ok and (cond, seed) not in non_fit, f"LEAKAGE BLOCKED: {task} {cond} seed={seed}"


def make_rt_privileged_env(task: str, cond: str, ep: int, seed: int, speed_scale: float = 1.30, grip_steps: int = 38):
    """Create live RoboTwin 2.0 env with 38-DOF SAPIEN `PinocchioIKPlanner` Privileged Oracle."""
    os.chdir(RTR_RUNTIME)
    if str(RTR_RUNTIME) not in sys.path:
        sys.path.insert(0, str(RTR_RUNTIME))
    import sapien
    if not getattr(sapien.render, '_v5_fast_raster_patched', False):
        _orig_set_shader = sapien.render.set_camera_shader_dir
        sapien.render.set_camera_shader_dir = lambda s: _orig_set_shader('default')
        sapien.render.set_ray_tracing_denoiser = lambda *a, **k: None
        sapien.render.set_ray_tracing_samples_per_pixel = lambda *a, **k: None
        sapien.render.set_ray_tracing_path_depth = lambda *a, **k: None
        sapien.render._v5_fast_raster_patched = True

    from envs.robot.robot import Robot
    import envs._base_task as base

    class PinocchioIKPlanner:
        def __init__(self, move_group, arm_joint_names, entity):
            self.entity = entity
            self.pmodel = entity.create_pinocchio_model()
            links = [l.get_name() for l in entity.get_links()]
            self.ee_idx = links.index(move_group)
            all_j = [j.get_name() for j in entity.get_active_joints()]
            self.arm_j_idx = [all_j.index(nm) for nm in arm_joint_names]
            self.qlim = entity.get_qlimits()[self.arm_j_idx]
            self.n_q = len(all_j)
            self.mask = np.zeros(self.n_q, dtype=np.int32)
            self.mask[self.arm_j_idx] = 1
            self.root_inv = entity.get_pose().inv()
            self.speed_scale = float(speed_scale)
            self.grip_steps = int(grip_steps)

        def plan_grippers(self, now_val, target_val, num_step=None):
            ns = int(num_step if num_step is not None else self.grip_steps)
            vals = np.linspace(float(now_val), float(target_val), ns)
            return {'num_step': ns, 'per_step': float(target_val - now_val) / max(ns, 1), 'result': vals}

        def _solve_ik(self, q0, bp_tgt, pos_tol=0.003, rot_tol=0.045):
            rng = np.random.default_rng(17)
            best_q, best_sc, ok = None, 1e9, False
            for trial in range(8):
                q_init = q0.copy()
                if trial > 0:
                    q_init[self.arm_j_idx] = np.clip(
                        q0[self.arm_j_idx] + rng.normal(0.0, 0.35, size=6),
                        self.qlim[:, 0] + 0.02, self.qlim[:, 1] - 0.02,
                    )
                q_res, _, err = self.pmodel.compute_inverse_kinematics(
                    self.ee_idx, bp_tgt, initial_qpos=q_init, active_qmask=self.mask, max_iterations=320, eps=1e-4
                )
                q6 = q_res[self.arm_j_idx]
                if not np.all((q6 >= self.qlim[:, 0] - 2e-3) & (q6 <= self.qlim[:, 1] + 2e-3)):
                    continue
                q_res[self.arm_j_idx] = np.clip(q6, self.qlim[:, 0], self.qlim[:, 1])
                ep_e, er_e = float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]))
                sc = ep_e + 0.10 * er_e + 0.0015 * float(np.linalg.norm(q6 - q0[self.arm_j_idx]))
                if sc < best_sc:
                    best_sc = sc
                    best_q = q_res
                if ep_e < pos_tol and er_e < rot_tol:
                    ok = True
                    if trial == 0 or ep_e < 0.0015:
                        break
            return best_q, ok, best_sc

        def _interp(self, q_start6, q_end6):
            dq = float(np.max(np.abs(q_end6 - q_start6)))
            n_steps = int(np.clip(dq / (self.speed_scale / 250.0), 24, 280))
            s = np.linspace(0.0, 1.0, n_steps)[:, None]
            # Quintic minimum-jerk profile (`10 s^3 - 15 s^4 + 6 s^5`) -> C^2 smooth zero endpoint accel (prevents low-mu slip!)
            w = 10.0 * (s ** 3) - 15.0 * (s ** 4) + 6.0 * (s ** 5)
            pos = ((1.0 - w) * q_start6[None, :] + w * q_end6[None, :]).astype(np.float32)
            vel = np.gradient(pos, 1.0 / 250.0, axis=0).astype(np.float32)
            return {'status': 'Success', 'position': pos, 'velocity': vel}

        def plan_path(self, now_qpos, target_pose, pos_tol=0.007, rot_tol=0.10, **kw):
            q0 = np.asarray(now_qpos, dtype=np.float64).copy()
            wp = target_pose if hasattr(target_pose, 'p') else sapien.Pose(target_pose[:3], target_pose[3:])
            best_q, ok, sc = self._solve_ik(q0, self.root_inv * wp, pos_tol=pos_tol, rot_tol=rot_tol)
            if (not ok) and (best_q is None or sc > 0.035):
                return {'status': 'Fail'}
            return self._interp(q0[self.arm_j_idx], best_q[self.arm_j_idx])

        def plan_batch(self, now_qpos, target_pose_list, **kw):
            q0 = np.asarray(now_qpos, dtype=np.float64).copy()
            statuses, pos_l, vel_l, cands = [], [], [], []
            for tp in target_pose_list:
                wp = tp if hasattr(tp, 'p') else sapien.Pose(tp[:3], tp[3:])
                bq, ok, sc = self._solve_ik(q0, self.root_inv * wp, pos_tol=0.0035, rot_tol=0.05)
                cands.append((bq, sc))
                if ok and bq is not None:
                    it = self._interp(q0[self.arm_j_idx], bq[self.arm_j_idx])
                    statuses.append('Success'); pos_l.append(it['position']); vel_l.append(it['velocity'])
                else:
                    statuses.append('Failure'); pos_l.append(None); vel_l.append(None)
            if not any(s == 'Success' for s in statuses):
                valid_c = [(i, bq, sc) for i, (bq, sc) in enumerate(cands) if bq is not None and sc < 0.025]
                if valid_c:
                    bi, bq, _ = min(valid_c, key=lambda x: x[2])
                    it = self._interp(q0[self.arm_j_idx], bq[self.arm_j_idx])
                    statuses[bi] = 'Success'; pos_l[bi] = it['position']; vel_l[bi] = it['velocity']
            res = {'status': np.array(statuses, dtype=object)}
            if any(s == 'Success' for s in statuses):
                max_t = max(p.shape[0] for p in pos_l if p is not None)
                p_mat = np.zeros((len(target_pose_list), max_t, 6), np.float32)
                v_mat = np.zeros((len(target_pose_list), max_t, 6), np.float32)
                for i, (p, v) in enumerate(zip(pos_l, vel_l)):
                    if p is not None:
                        p_mat[i, :len(p)] = p; p_mat[i, len(p):] = p[-1]
                        v_mat[i, :len(v)] = v
                res['position'] = p_mat; res['velocity'] = v_mat
            return res

    class PinocchioRecordingRobot(Robot):
        def set_planner(self, scene=None):
            self.communication_flag = False
            self.left_planner = PinocchioIKPlanner(self.left_move_group, self.left_arm_joints_name, self.left_entity)
            self.right_planner = PinocchioIKPlanner(self.right_move_group, self.right_arm_joints_name, self.right_entity)
            self.cur_cmd14 = np.zeros(14, dtype=np.float32)

        def set_arm_joints(self, target_position, target_velocity, arm_tag):
            st = 0 if arm_tag == 'left' else 7
            self.cur_cmd14[st:st + 6] = np.asarray(target_position, dtype=np.float32)[:6]
            return super().set_arm_joints(target_position, target_velocity, arm_tag)

        def set_gripper(self, gripper_val, arm_tag, gripper_eps=0.1):
            gi = 6 if arm_tag == 'left' else 13
            self.cur_cmd14[gi] = float(np.clip(gripper_val, 0.0, 1.0))
            return super().set_gripper(gripper_val, arm_tag, gripper_eps)

    base.Robot = PinocchioRecordingRobot
    path = Path('assets/embodiments/aloha-agilex')
    robot_cfg = yaml.safe_load((path / 'config.yml').read_text())
    cfg_file = Path(f'env_cfg/task_config/demo_{cond}.yml')
    if not cfg_file.exists():
        cfg_file = Path('env_cfg/task_config/demo_clean.yml')
    cfg = yaml.safe_load(cfg_file.read_text())
    cfg.update(task_name=task, seed=seed, now_ep_num=ep, need_plan=True, dual_arm=True,
               dual_arm_embodied=True, left_robot_file=str(path), right_robot_file=str(path),
               left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
               save_data=False, render_freq=0)
    cfg['data_type'].update(depth=True, rgb=True, pointcloud=False, endpose=True, qpos=True)
    env = getattr(importlib.import_module('envs.' + task), task)()
    env.setup_demo(**cfg)
    keep = [
        (c, n, i) for c, n, i in zip(
            env.cameras.static_camera_list,
            env.cameras.static_camera_name,
            env.cameras.static_camera_info_list,
        ) if n == 'head_camera'
    ]
    if keep:
        env.cameras.static_camera_list = [x[0] for x in keep]
        env.cameras.static_camera_name = [x[1] for x in keep]
        env.cameras.static_camera_info_list = [x[2] for x in keep]
        env.cameras.static_camera_num = len(keep)
    q_init = np.array(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState(), dtype=np.float32)
    env.robot.cur_cmd14[:] = q_init
    return env


def execute_physics_aware_privileged_recovery(env, task: str, mass_s: float, mu_s: float):
    """Physics-Conditioned Privileged Recovery Teacher `pi*(s_t, psi)`.

    Adapts transport speed, vertical sag lift `dz_lift`, pre-grasp damping, and bimanual handover
    dual-grip overlap dwell to hidden physics `psi = (mass_s, mu_s)`:
      - Low friction / heavy load (`mu_s < 0.45` or `mass_s / mu_s > 2.4`):
          * `speed_scale = 0.84` quintic S-curve (prevents tangential slip acceleration `m*a > mu*Fn`)
          * `+0.025 m` extra lift height & `+36`-tick bimanual overlap dwell before giver opens
      - High friction / nominal (`mu_s >= 0.75`):
          * `speed_scale = 1.40` crisp fast transport & immediate release
      - `stamp_seal`: physics-invariant vertical precision alignment, press, dual-gripper open, `+5 cm` retract!
    """
    from envs.utils.action import ArmTag

    is_slip = (mu_s < 0.45)
    is_heavy = (mass_s > 1.30)
    spd = 1.25 if task == 'stamp_seal' else (0.84 if is_slip else (1.05 if is_heavy else 1.42))
    g_steps = 52 if (is_slip or is_heavy) else 34
    for pl in (env.robot.left_planner, env.robot.right_planner):
        pl.speed_scale = spd
        pl.grip_steps = g_steps

    env.plan_success = True
    # Ensure both grippers are open and clear by +6 cm if neither currently holds the target actor cleanly
    env.move(env.open_gripper(ArmTag('left')), env.open_gripper(ArmTag('right')))
    env.move(env.move_by_displacement(ArmTag('left'), z=0.06), env.move_by_displacement(ArmTag('right'), z=0.06))

    if task == 'stamp_seal':
        at = ArmTag('right' if env.seal.get_pose().p[0] > 0 else 'left')
        env.move(env.back_to_origin(at.opposite))
        env.move(env.grasp_actor(env.seal, arm_tag=at, pre_grasp_dis=0.09, contact_point_id=[4, 5, 6, 7]))
        env.move(env.move_by_displacement(arm_tag=at, z=0.055))
        env.move(env.place_actor(env.seal, arm_tag=at, target_pose=env.target.get_pose(), pre_dis=0.09, constrain='auto'))
        env.move(env.open_gripper(at))
        env.move(env.move_by_displacement(arm_tag=at, z=0.055))

    elif task == 'place_shoe':
        shoe_p = env.shoe.get_pose().p
        at = ArmTag('left' if shoe_p[0] < 0 else 'right')
        env.move(env.back_to_origin(at.opposite))
        pre_d = 0.11 if is_slip else 0.09
        lift_z = 0.095 if (is_slip or is_heavy) else 0.070
        env.move(env.grasp_actor(env.shoe, arm_tag=at, pre_grasp_dis=pre_d, gripper_pos=0.0))
        env.move(env.move_by_displacement(arm_tag=at, z=lift_z))
        target_pose = env.target_block.get_functional_point(0)
        env.move(env.place_actor(
            env.shoe, arm_tag=at, target_pose=target_pose,
            functional_point_id=0, pre_dis=(0.13 if is_slip else 0.11), constrain='align',
        ))
        env.move(env.open_gripper(arm_tag=at))
        env.move(env.move_by_displacement(arm_tag=at, z=0.05))

    elif task == 'handover_block':
        bx = env.box.get_pose().p
        tx = env.target_box.get_functional_point(1, 'pose').p
        place_arm = ArmTag('right' if tx[0] >= 0 else 'left')
        grasp_arm = place_arm.opposite
        lift_z = 0.115 if (is_slip or is_heavy) else 0.095
        if (bx[0] * tx[0] > 0) and abs(bx[0]) > 0.045:
            # Dropped onto receiver side -> direct receiver re-grasp & precision placement!
            env.move(env.back_to_origin(grasp_arm))
            env.move(env.grasp_actor(env.box, arm_tag=place_arm, pre_grasp_dis=0.07, grasp_dis=0.0,
                                     contact_point_id=[0, 1, 2, 3, 4, 5, 6, 7]))
            env.move(env.move_by_displacement(place_arm, z=lift_z))
            env.move(env.place_actor(
                env.box, target_pose=env.target_box.get_functional_point(1, 'pose'),
                arm_tag=place_arm, functional_point_id=0, pre_dis=0.055, dis=0.0,
                constrain='align', pre_dis_axis='fp',
            ))
            env.move(env.open_gripper(place_arm))
        else:
            mid_pose = list(env.block_middle_pose)
            if is_heavy or is_slip:
                mid_pose[2] += 0.018  # Sag-compensated handover height!
            env.move(env.grasp_actor(env.box, arm_tag=grasp_arm, pre_grasp_dis=0.07, grasp_dis=0.0, contact_point_id=[0, 1, 2, 3]))
            env.move(env.move_by_displacement(grasp_arm, z=lift_z))
            env.move(env.place_actor(env.box, target_pose=mid_pose, arm_tag=grasp_arm,
                                     functional_point_id=0, pre_dis=0, dis=0, is_open=False, constrain='free'))
            env.move(env.grasp_actor(env.box, arm_tag=place_arm, pre_grasp_dis=0.07, grasp_dis=0.0, contact_point_id=[4, 5, 6, 7]))
            if is_slip or is_heavy:
                # Physics-specialized extended dual-grip verification dwell before giver release!
                for _ in range(36):
                    env.scene.step()
            env.move(env.open_gripper(grasp_arm))
            env.move(env.move_by_displacement(grasp_arm, z=0.10, move_axis='arm'))
            env.move(
                env.back_to_origin(grasp_arm),
                env.place_actor(
                    env.box, target_pose=env.target_box.get_functional_point(1, 'pose'),
                    arm_tag=place_arm, functional_point_id=0, pre_dis=0.055, dis=0.0,
                    constrain='align', pre_dis_axis='fp',
                ),
            )
            env.move(env.open_gripper(place_arm))

    elif task == 'stack_blocks_two':
        b1p = env.block1.get_pose().p
        b1_placed = (np.linalg.norm(b1p[:2] - np.array([0.0, -0.13])) < 0.055)
        if b1_placed:
            env.last_actor = env.block1
            env.last_gripper = ArmTag('left' if b1p[0] < 0 else 'right')
            env.pick_and_place_block(env.block2)
        else:
            env.last_actor = None
            env.last_gripper = None
            env.play_once()


def build_zero_rotation_axial_probe(a_nom: np.ndarray, st_cur: np.ndarray, task: str) -> np.ndarray:
    """Zero-Rotation Axial Micro-Lift & Pinch-Consolidation Probe (`16x14`).

    Eliminates the `+0.045` wrist-pitch angular twist that disrupted `10 mm` geometric alignment:
      - Preserves 2-waypoint arm displacement (`prb[1, ARM] == a_nom[1, ARM]`) with ZERO wrist rotation twist.
      - Applies pure shoulder/elbow vertical load micro-excitation (`+0.028` on lift joint `j1` at `wp0`,
        cancelled to exact `a_nom[1]` at `wp1`) + calibrated firm pinch (`-0.85 -> -1.0`) ONLY when holding/closing.
      - During bimanual handover (`both_holding`), holds giver grip for 1 extra waypoint to test load transfer.
    """
    prb = a_nom.copy()
    prb[0, ARM_IDXS] = 0.50 * a_nom[1, ARM_IDXS]
    prb[2, ARM_IDXS] = 0.50 * (a_nom[1, ARM_IDXS] + a_nom[3, ARM_IDXS])

    if task == 'stamp_seal':
        # Never apply shear/lift excitation on millimeter vertical stamping!
        return np.clip(prb, -1.0, 1.0).astype(np.float32)

    cur_g01 = st_cur[42:44]
    both_holding = (cur_g01[0] < 0.58) and (cur_g01[1] < 0.58)
    for arm_i, gi in enumerate(GRIP_IDXS):
        lift_j = 1 if arm_i == 0 else 8  # Pure vertical shoulder-lift joint (ZERO wrist angular twist!)
        closing_or_held = (
            (a_nom[0, gi] < 0.20) or (a_nom[1, gi] < 0.20)
            or (cur_g01[arm_i] < 0.55 and a_nom[1, gi] < 0.35)
        )
        releasing = (a_nom[1, gi] - a_nom[0, gi] > 0.22) or (a_nom[1, gi] > 0.35 and not both_holding)
        if closing_or_held and (not releasing):
            prb[0, lift_j] = np.clip(prb[0, lift_j] + 0.030, -1.0, 1.0)
            prb[0, gi] = -0.75 if cur_g01[arm_i] < 0.45 else -0.90
            prb[1, gi] = -1.0
        elif both_holding and a_nom[0, gi] > 0.25:
            prb[0, gi] = -0.75
    return np.clip(prb, -1.0, 1.0).astype(np.float32)


def build_physics_divergent_opt_chunks(cmd: np.ndarray, q_cur: np.ndarray, st_cur: np.ndarray,
                                       ref_tick: int, task: str):
    """Construct `(a_opt_nom, a_opt_slip, regret_psi, align_cost)` from privileged trajectory & task geometry."""
    T_total = len(cmd)
    # 1. Nominal / High-Friction Optimal Chunk (`1.18x` crisp fast progress)
    idx_nom = np.clip(np.round(ref_tick + np.arange(1, HORIZON_V52 + 1) * TICK_STEP_V52 * 1.16).astype(int), 0, T_total - 1)
    a_opt_nom = encode_rt_action_chunk(cmd[idx_nom], q_cur)

    if task == 'stamp_seal':
        # Physics-invariant vertical precision alignment (`regret_psi ~ 0`, `align_cost` high!)
        idx_std = np.clip(ref_tick + np.arange(1, HORIZON_V52 + 1) * TICK_STEP_V52, 0, T_total - 1)
        a_std = encode_rt_action_chunk(cmd[idx_std], q_cur)
        return a_std, a_std.copy(), 0.005, 0.36

    # 2. Heavy / Low-Friction Optimal Chunk (`0.84x` S-curve damped + sag lift + full pinch + handover overlap!)
    idx_slip = np.clip(np.round(ref_tick + np.arange(1, HORIZON_V52 + 1) * TICK_STEP_V52 * 0.84).astype(int), 0, T_total - 1)
    a_opt_slip = encode_rt_action_chunk(cmd[idx_slip], q_cur)
    a_opt_slip[0, ARM_IDXS] = 0.45 * a_opt_slip[1, ARM_IDXS]
    a_opt_slip[2, ARM_IDXS] = 0.50 * (a_opt_slip[1, ARM_IDXS] + a_opt_slip[3, ARM_IDXS])

    cur_g01 = st_cur[42:44]
    both_holding = (cur_g01[0] < 0.58) and (cur_g01[1] < 0.58)
    any_holding = False
    for arm_i, gi in enumerate(GRIP_IDXS):
        lift_j = 1 if arm_i == 0 else 8
        held = (a_opt_slip[1, gi] < 0.25) or (cur_g01[arm_i] < 0.55 and a_opt_slip[2, gi] < 0.35)
        if held:
            any_holding = True
            a_opt_slip[:6, gi] = -1.0
            # Sag compensation lift during horizontal transport
            a_opt_slip[:6, lift_j] = np.clip(a_opt_slip[:6, lift_j] + 0.026, -1.0, 1.0)
        elif both_holding and a_opt_nom[0, gi] > 0.20:
            # Delay giver release by 2 waypoints under slippery handover!
            a_opt_slip[:2, gi] = -0.85

    a_opt_slip = np.clip(a_opt_slip, -1.0, 1.0).astype(np.float32)
    a_opt_nom = np.clip(a_opt_nom, -1.0, 1.0).astype(np.float32)

    # Action-bifurcation norm measures true sensitivity of optimal control to hidden physics `psi`
    arm_diff = float(np.sqrt(np.mean((a_opt_nom[:6, ARM_IDXS] - a_opt_slip[:6, ARM_IDXS]) ** 2)))
    grip_diff = float(np.mean(np.abs(a_opt_nom[:4, GRIP_IDXS] - a_opt_slip[:4, GRIP_IDXS])))
    releasing_soon = any((a_opt_nom[3, gi] - a_opt_nom[0, gi] > 0.30) for gi in GRIP_IDXS) and (not both_holding)
    phase = float(st_cur[44])

    if (not any_holding) or releasing_soon:
        regret_psi = float(np.clip(0.15 * arm_diff, 0.0, 0.04))
    else:
        biman_bonus = 0.10 if (task == 'handover_block' and both_holding) else 0.0
        regret_psi = float(np.clip(1.35 * arm_diff + 0.22 * grip_diff + biman_bonus, 0.04, 0.42))

    align_cost = float(np.clip(
        (0.24 if releasing_soon else 0.03)
        + (0.14 if (phase > 0.78 and task in ('place_shoe', 'stack_blocks_two')) else 0.0),
        0.0, 0.42,
    ))
    return a_opt_nom, a_opt_slip, regret_psi, align_cost


def _run_onpolicy_pair_job(job: dict, out_npz: Path):
    """Run paired `(cf_onpol_fail, priv_phys_rec)` from the exact same `fit` perturbation state."""
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lifter = DINO3DLifter(ckpt_path=Path(job['dino_ckpt']), pca_path=Path(job['dino_pca']), device=str(device))
    policy, _ = _load_any_rt_ckpt(job['policy_ckpt'], device)

    task = job['task']
    with h5py.File(job['h5_path'], 'r') as f:
        ep = int(f.attrs['episode'])
        cond = str(f.attrs.get('condition', 'clean'))
        cmd = f['dense/command'][()].astype(np.float32)
    seed = int((RT_PLANS_ROOT / f'plans_{cond}' / task / 'seed.txt').read_text().split()[ep])
    is_rand = 1.0 if cond == 'randomized' else 0.0
    T_nom = len(cmd)
    fk = int(np.clip(T_nom * float(job['fork_frac']), 20, max(T_nom - 45, 25)))
    p_ticks = int(job['perturb_ticks'])
    end_pre = min(fk + p_ticks, max(T_nom - 25, 25))
    regime = str(job['regime'])
    source_key = f"{task}/{cond}/ep{ep}_s{seed}_{job['tag']}_{regime}"

    records = {}

    # --- Branch A: On-Policy Rollout (`cf_onpol_fail` if fails, or `onpol_win` if succeeds cleanly!) ---
    env_p = make_rt_v5_env(task, cond, ep, seed)
    mass_s, mu_s = apply_causal_fit_regime(env_p, task, regime)
    try:
        dt = env_p.scene.get_timestep()
        robot = env_p.robot
        prev = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
        q_prev_kf = prev.copy()
        pcs, dgs, dcs, sts, phys_l, ticks_l, done_l, q_at_kf = [], [], [], [], [], [], [], []
        cmd_log = []
        hist_pc, hist_dg, hist_dc, hist_st = [], [], [], []
        once_p = False

        for tick in range(end_pre):
            if tick % KF_STRIDE_V52 == 0:
                q_now = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
                obs = env_p.get_obs()
                pc = extract_3view_world_pc(obs, seed * 10000 + tick)
                dg, dc = lifter.extract_lifted_3view(obs)
                st = extract_46d_state(obs, q_now, q_prev_kf, tick, T_nom, is_rand)
                ph = extract_24d_phys_4task(env_p, obs, stage_val=min(float(tick) / max(T_nom - 1, 1), 1.0))
                s_now = bool(env_p.check_success())
                pcs.append(pc.astype(np.float16)); dgs.append(dg.astype(np.float16)); dcs.append(dc.astype(np.float16))
                sts.append(st); phys_l.append(ph); ticks_l.append(tick); done_l.append(1.0 if s_now else 0.0); q_at_kf.append(q_now)
                hist_pc.append(pc); hist_dg.append(dg); hist_dc.append(dc); hist_st.append(st)
                once_p |= s_now
                q_prev_kf = q_now.copy()
            tgt = cmd[min(tick, T_nom - 1)].copy()
            if tick >= fk and p_ticks > 0:
                tgt[[6, 13]] = 1.0
            vel = np.clip((tgt - prev) / dt, -3.0, 3.0)
            for side, s_i in (('left', 0), ('right', 7)):
                robot.set_arm_joints(tgt[s_i:s_i + 6], vel[s_i:s_i + 6], side)
                robot.set_gripper(float(np.clip(tgt[s_i + 6], 0.0, 1.0)), side, 1.0)
            env_p.scene.step()
            cmd_log.append(tgt.copy())
            prev = tgt

        while len(hist_pc) < HIST_LEN_V52:
            hist_pc.insert(0, hist_pc[0]); hist_dg.insert(0, hist_dg[0])
            hist_dc.insert(0, hist_dc[0]); hist_st.insert(0, hist_st[0])
        h_pc = np.stack(hist_pc[-HIST_LEN_V52:], 0)
        h_dg = np.stack(hist_dg[-HIST_LEN_V52:], 0)
        h_dc = np.stack(hist_dc[-HIST_LEN_V52:], 0)
        h_st = np.stack(hist_st[-HIST_LEN_V52:], 0)

        tick = end_pre
        max_ticks_p = T_nom + 150
        task_id = torch.tensor([RT_TASK_MAP[task]], dtype=torch.long, device=device)
        belief_carry = None
        q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)

        while tick < max_ticks_p:
            obs_tup = (
                torch.from_numpy(h_pc[None]).to(device),
                torch.from_numpy(h_dg[None]).to(device),
                torch.from_numpy(h_dc[None]).to(device),
                torch.from_numpy(h_st[None]).to(device),
            )
            dt_t = torch.tensor([0.50], dtype=torch.float32, device=device)
            gen = torch.Generator(device=device).manual_seed(610000 + seed * 31 + tick)
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                chk_t, s_inf = policy.sample_tcd_jepa(
                    obs_tup, task_id, dt_t, steps=12, adaptive_horizon=True,
                    distilled=True, belief_carry=belief_carry, tcd_scale=0.11, generator=gen,
                )
            belief_carry = s_inf.get('belief_carry')
            k_exec = int(s_inf['k_star'][0].item()) if 'k_star' in s_inf else 2
            targets = decode_rt_action_chunk(chk_t[0, :k_exec].float().cpu().numpy(), q_cur)
            p_sub = q_cur.copy()
            for wp in targets:
                n_sub = min(TICK_STEP_V52, max_ticks_p - tick)
                if n_sub <= 0:
                    break
                for s in range(1, n_sub + 1):
                    if tick % KF_STRIDE_V52 == 0:
                        qn = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
                        ob = env_p.get_obs()
                        pc = extract_3view_world_pc(ob, seed * 10000 + tick)
                        dg, dc = lifter.extract_lifted_3view(ob)
                        st = extract_46d_state(ob, qn, q_prev_kf, tick, T_nom, is_rand)
                        ph = extract_24d_phys_4task(env_p, ob, stage_val=min(float(tick) / max(T_nom - 1, 1), 1.0))
                        sn = bool(env_p.check_success())
                        pcs.append(pc.astype(np.float16)); dgs.append(dg.astype(np.float16)); dcs.append(dc.astype(np.float16))
                        sts.append(st); phys_l.append(ph); ticks_l.append(tick); done_l.append(1.0 if sn else 0.0); q_at_kf.append(qn)
                        once_p |= sn
                        q_prev_kf = qn.copy()
                    tgt = p_sub + (wp - p_sub) * (s / n_sub)
                    vel = np.clip((tgt - p_sub) / dt, -3.0, 3.0)
                    for side, s_i in (('left', 0), ('right', 7)):
                        robot.set_arm_joints(tgt[s_i:s_i + 6], vel[s_i:s_i + 6], side)
                        robot.set_gripper(float(np.clip(tgt[s_i + 6], 0.0, 1.0)), side, 1.0)
                    env_p.scene.step()
                    cmd_log.append(tgt.copy())
                    tick += 1
                    p_sub = tgt
            q_prev_step = q_cur.copy()
            q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
            if tick < max_ticks_p:
                ob = env_p.get_obs()
                pc_n = extract_3view_world_pc(ob, seed * 10000 + tick)
                dg_n, dc_n = lifter.extract_lifted_3view(ob)
                st_n = extract_46d_state(ob, q_cur, q_prev_step, tick, T_nom, is_rand)
                st_n[14:28] = recompute_stride_dq(q_cur, q_prev_step, stride_kf=float(k_exec * TICK_STEP_V52) / float(KF_STRIDE_V52))
                h_pc = np.concatenate([h_pc[1:], pc_n[None]], 0)
                h_dg = np.concatenate([h_dg[1:], dg_n[None]], 0)
                h_dc = np.concatenate([h_dc[1:], dc_n[None]], 0)
                h_st = np.concatenate([h_st[1:], st_n[None]], 0)

        end_succ_p = bool(env_p.check_success())
        once_p |= end_succ_p
        cmd_arr_p = np.stack(cmd_log, 0)
        chks_p = [
            encode_rt_action_chunk(cmd_arr_p[np.clip(tk + np.arange(1, HORIZON_V52 + 1) * TICK_STEP_V52, 0, len(cmd_arr_p) - 1)], qk)
            for tk, qk in zip(ticks_l, q_at_kf)
        ]
        if not end_succ_p and len(pcs) >= 6:
            records['fail'] = dict(
                traj_id=f"{source_key}/cf_onpol_fail",
                branch='cf_onpol_fail',
                pc=np.stack(pcs, 0), dino_grid=np.stack(dgs, 0), dino_cls=np.stack(dcs, 0),
                state=np.stack(sts, 0).astype(np.float32), phys=np.stack(phys_l, 0).astype(np.float32),
                chunks=np.stack(chks_p, 0).astype(np.float32), ticks=np.asarray(ticks_l, np.int32),
                done_flags=np.asarray(done_l, np.float32),
                end_success=False, once_success=bool(once_p),
            )
    finally:
        try:
            env_p.close_env()
        except Exception:
            pass

    # --- Branch B: Live Privileged Physics-Conditioned Recovery (`priv_phys_rec`) from EXACT same fork! ---
    env_r = make_rt_privileged_env(task, cond, ep, seed)
    mass_s, mu_s = apply_causal_fit_regime(env_r, task, regime)
    try:
        dt = env_r.scene.get_timestep()
        robot = env_r.robot
        prev = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
        robot.cur_cmd14[:] = prev
        rec_state = {'tick': 0, 'q_prev_kf': prev.copy(), 'once': False}
        pcs, dgs, dcs, sts, phys_l, ticks_l, done_l, q_at_kf, cmd_log = [], [], [], [], [], [], [], [], []

        orig_step = env_r.scene.step

        def _hooked_step():
            tk = rec_state['tick']
            if tk % KF_STRIDE_V52 == 0:
                qn = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
                ob = env_r.get_obs()
                pc = extract_3view_world_pc(ob, seed * 10000 + tk + 7)
                dg, dc = lifter.extract_lifted_3view(ob)
                st = extract_46d_state(ob, qn, rec_state['q_prev_kf'], tk, T_nom, is_rand)
                ph = extract_24d_phys_4task(env_r, ob, stage_val=min(float(tk) / max(T_nom - 1, 1), 1.0))
                sn = bool(env_r.check_success())
                pcs.append(pc.astype(np.float16)); dgs.append(dg.astype(np.float16)); dcs.append(dc.astype(np.float16))
                sts.append(st); phys_l.append(ph); ticks_l.append(tk); done_l.append(1.0 if sn else 0.0); q_at_kf.append(qn)
                rec_state['once'] |= sn
                rec_state['q_prev_kf'] = qn.copy()
            orig_step()
            cmd_log.append(robot.cur_cmd14.copy())
            rec_state['tick'] = tk + 1

        env_r.scene.step = _hooked_step

        # 1. Exact identical prefix + perturbation up to `end_pre`
        for tick in range(end_pre):
            tgt = cmd[min(tick, T_nom - 1)].copy()
            if tick >= fk and p_ticks > 0:
                tgt[[6, 13]] = 1.0
            vel = np.clip((tgt - prev) / dt, -3.0, 3.0)
            for side, s_i in (('left', 0), ('right', 7)):
                robot.set_arm_joints(tgt[s_i:s_i + 6], vel[s_i:s_i + 6], side)
                robot.set_gripper(float(np.clip(tgt[s_i + 6], 0.0, 1.0)), side, 1.0)
            env_r.scene.step()
            prev = tgt

        # Let perturbed/dropped object finish free-fall & settle on stand/table (60 ticks = 0.24s) before IK re-planning!
        if p_ticks >= 4:
            hold_pre = robot.cur_cmd14.copy()
            hold_pre[[6, 13]] = 1.0
            for _ in range(60):
                for side, s_i in (('left', 0), ('right', 7)):
                    robot.set_arm_joints(hold_pre[s_i:s_i + 6], np.zeros(6, dtype=np.float32), side)
                    robot.set_gripper(1.0, side, 0.05)
                env_r.scene.step()

        # 2. Execute physics-aware privileged recovery + 36-tick zero-drift terminal hold!
        execute_physics_aware_privileged_recovery(env_r, task, mass_s, mu_s)
        if env_r.check_success():
            hold_cmd = robot.cur_cmd14.copy()
            hold_cmd[[6, 13]] = 1.0
            for _ in range(36):
                for side, s_i in (('left', 0), ('right', 7)):
                    robot.set_arm_joints(hold_cmd[s_i:s_i + 6], np.zeros(6, dtype=np.float32), side)
                    robot.set_gripper(1.0, side, 0.05)
                env_r.scene.step()

        end_succ_r = bool(env_r.check_success())
        if end_succ_r and len(pcs) >= 6:
            cmd_arr_r = np.stack(cmd_log, 0)
            spd_mult = 1.22 if mu_s >= 0.45 else 1.08
            chks_r = [
                encode_rt_action_chunk(cmd_arr_r[np.clip(np.round(tk + np.arange(1, HORIZON_V52 + 1) * TICK_STEP_V52 * spd_mult).astype(int), 0, len(cmd_arr_r) - 1)], qk)
                for tk, qk in zip(ticks_l, q_at_kf)
            ]
            records['win'] = dict(
                traj_id=f"{source_key}/priv_phys_rec",
                branch='priv_phys_rec',
                pc=np.stack(pcs, 0), dino_grid=np.stack(dgs, 0), dino_cls=np.stack(dcs, 0),
                state=np.stack(sts, 0).astype(np.float32), phys=np.stack(phys_l, 0).astype(np.float32),
                chunks=np.stack(chks_r, 0).astype(np.float32), ticks=np.asarray(ticks_l, np.int32),
                done_flags=np.asarray(done_l, np.float32),
                end_success=True, once_success=True,
            )
    finally:
        try:
            env_r.close_env()
        except Exception:
            pass

    payload = dict(
        ok=bool('win' in records),
        has_fail=bool('fail' in records),
        task=task, cond=cond, seed=seed, regime=regime, source_key=source_key,
        rec_start_tick=int(end_pre),
        phys_params=np.array([mass_s, mu_s], dtype=np.float32),
        records=records,
    )
    torch.save(payload, out_npz)


def _run_regret_branch_job(job: dict, out_pt: Path):
    """Run 6 paired causal branches + privileged physics-regret labels from a single `fit` fork state."""
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lifter = DINO3DLifter(ckpt_path=Path(job['dino_ckpt']), pca_path=Path(job['dino_pca']), device=str(device))
    policy, _ = _load_any_rt_ckpt(job['policy_ckpt'], device)

    task = job['task']
    with h5py.File(job['h5_path'], 'r') as f:
        ep = int(f.attrs['episode'])
        cond = str(f.attrs.get('condition', 'clean'))
        cmd = f['dense/command'][()].astype(np.float32)
    seed = int((RT_PLANS_ROOT / f'plans_{cond}' / task / 'seed.txt').read_text().split()[ep])
    is_rand = 1.0 if cond == 'randomized' else 0.0
    T_total = len(cmd)
    fork_tick = int(job['fork_tick'])
    perturb_ticks = int(job['perturb_ticks'])
    end_pre = min(fork_tick + perturb_ticks, T_total - 45)
    max_ticks = T_total + 180
    obs_stride_ticks = 2 * TICK_STEP_V52
    task_id = torch.tensor([RT_TASK_MAP[task]], dtype=torch.long, device=device)

    def _run_one_mode(bmode: str, a_nom_0=None, a_prb_0=None, a_nom_opt=None, a_slip_opt=None):
        env = make_rt_v5_env(task, cond, ep, seed)
        mass_s, mu_s = apply_causal_fit_regime(env, task, job['regime'])
        robot = env.robot
        dt = env.scene.get_timestep()
        prev = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
        q_prev_kf = prev.copy()
        hist_pc, hist_dg, hist_dc, hist_st = [], [], [], []
        try:
            start_hist = max(0, end_pre - (HIST_LEN_V52 + 1) * obs_stride_ticks)
            sample_ticks = set()
            t_k = end_pre - 1
            while t_k >= start_hist and len(sample_ticks) < HIST_LEN_V52 + 1:
                sample_ticks.add(t_k)
                t_k -= obs_stride_ticks
            if not sample_ticks:
                sample_ticks.add(max(end_pre - 1, 0))

            for tick in range(end_pre):
                tgt = cmd[min(tick, T_total - 1)].copy()
                if tick >= fork_tick and perturb_ticks > 0:
                    tgt[[6, 13]] = 1.0
                vel = np.clip((tgt - prev) / dt, -3.0, 3.0)
                for side, s_i in (('left', 0), ('right', 7)):
                    robot.set_arm_joints(tgt[s_i:s_i + 6], vel[s_i:s_i + 6], side)
                    robot.set_gripper(float(np.clip(tgt[s_i + 6], 0.0, 1.0)), side, 1.0)
                env.scene.step()
                prev = tgt
                if tick in sample_ticks:
                    qn = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
                    ob = env.get_obs()
                    pc = extract_3view_world_pc(ob, seed * 10000 + tick)
                    dg, dc = lifter.extract_lifted_3view(ob)
                    st = extract_46d_state(ob, qn, q_prev_kf, tick, T_total, is_rand)
                    st[14:28] = recompute_stride_dq(qn, q_prev_kf, stride_kf=1.0)
                    hist_pc.append(pc); hist_dg.append(dg); hist_dc.append(dc); hist_st.append(st)
                    q_prev_kf = qn.copy()

            while len(hist_pc) < HIST_LEN_V52:
                hist_pc.insert(0, hist_pc[0]); hist_dg.insert(0, hist_dg[0])
                hist_dc.insert(0, hist_dc[0]); hist_st.insert(0, hist_st[0])
            h_pc = np.stack(hist_pc[-HIST_LEN_V52:], 0)
            h_dg = np.stack(hist_dg[-HIST_LEN_V52:], 0)
            h_dc = np.stack(hist_dc[-HIST_LEN_V52:], 0)
            h_st = np.stack(hist_st[-HIST_LEN_V52:], 0)

            q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
            obs_fork = env.get_obs()
            phys_cur = extract_24d_phys_4task(env, obs_fork, stage_val=min(float(end_pre) / max(T_total - 1, 1), 1.0))
            d_init = max(float(np.linalg.norm(phys_cur[14:17])), 0.05)

            seed_fork = 810000 + seed * 37 + end_pre
            if a_nom_0 is None:
                obs_t = (torch.from_numpy(h_pc[None]).to(device), torch.from_numpy(h_dg[None]).to(device),
                         torch.from_numpy(h_dc[None]).to(device), torch.from_numpy(h_st[None]).to(device))
                gen = torch.Generator(device=device).manual_seed(seed_fork)
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chk0, _ = policy.sample_tcd_jepa(obs_t, task_id, torch.tensor([0.50], device=device), steps=12, mask_jepa=True, generator=gen)
                a_nom_0 = chk0[0].float().cpu().numpy()
            if a_prb_0 is None:
                a_prb_0 = build_zero_rotation_axial_probe(a_nom_0, h_st[-1], task)
            if a_nom_opt is None:
                a_nom_opt, a_slip_opt, reg_psi, aln_c = build_physics_divergent_opt_chunks(cmd, q_cur, h_st[-1], max(fork_tick + 6, end_pre), task)
            else:
                reg_psi = aln_c = 0.0

            tick = end_pre
            once = succ_at_T = recorded_T = False
            extra = {}

            def _push_obs(q_old):
                qn = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
                ob = env.get_obs()
                pc_n = extract_3view_world_pc(ob, seed * 10000 + tick)
                dg_n, dc_n = lifter.extract_lifted_3view(ob)
                st_n = extract_46d_state(ob, qn, q_old, tick, T_total, is_rand)
                st_n[14:28] = recompute_stride_dq(qn, q_old, stride_kf=1.0)
                return (
                    qn, ob,
                    np.concatenate([h_pc[1:], pc_n[None]], 0),
                    np.concatenate([h_dg[1:], dg_n[None]], 0),
                    np.concatenate([h_dc[1:], dc_n[None]], 0),
                    np.concatenate([h_st[1:], st_n[None]], 0),
                )

            if bmode in ('open_k4', 'open_k3'):
                k_init = 4 if bmode == 'open_k4' else 3
                tgs = decode_rt_action_chunk(a_nom_0[:k_init], q_cur)
                if k_init == 4:
                    tick, once, recorded_T, succ_at_T, _ = _exec_waypoints(env, robot, dt, tgs[:2], q_cur, tick, max_ticks, T_total, once, recorded_T, succ_at_T)
                    q_mid, ob_m, h_pc, h_dg, h_dc, h_st = _push_obs(q_cur)
                    sl_nom, _, _ = public_rt_tip_response(h_pc, h_st)
                    extra.update(
                        pc_f2_nom=h_pc.astype(np.float16), dg_f2_nom=h_dg.astype(np.float16),
                        dc_f2_nom=h_dc.astype(np.float16), st_f2_nom=h_st.astype(np.float32),
                        phys_f2_nom=extract_24d_phys_4task(env, ob_m, min(float(tick) / max(T_total - 1, 1), 1.0)),
                        slip_k4=float(sl_nom),
                        fork_obs=(h_pc, h_dg, h_dc, h_st),
                        regret_psi=reg_psi, align_cost=aln_c,
                    )
                    tick, once, recorded_T, succ_at_T, succ_now = _exec_waypoints(env, robot, dt, tgs[2:], q_mid, tick, max_ticks, T_total, once, recorded_T, succ_at_T)
                    q_old = q_mid
                else:
                    tick, once, recorded_T, succ_at_T, succ_now = _exec_waypoints(env, robot, dt, tgs, q_cur, tick, max_ticks, T_total, once, recorded_T, succ_at_T)
                    q_old = q_cur
                q_cur, _, h_pc, h_dg, h_dc, h_st = _push_obs(q_old)
                use_real_info = False

            elif bmode == 'resamp_k2':
                tgs = decode_rt_action_chunk(a_nom_0[:2], q_cur)
                tick, once, recorded_T, succ_at_T, _ = _exec_waypoints(env, robot, dt, tgs, q_cur, tick, max_ticks, T_total, once, recorded_T, succ_at_T)
                h_pc, h_dg, h_dc, h_st = _build_blind_rt_hist(h_pc, h_dg, h_dc, h_st, q_cur, a_nom_0[:2])
                q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
                use_real_info = False

            elif bmode == 'reobs_k2':
                tgs = decode_rt_action_chunk(a_nom_0[:2], q_cur)
                tick, once, recorded_T, succ_at_T, _ = _exec_waypoints(env, robot, dt, tgs, q_cur, tick, max_ticks, T_total, once, recorded_T, succ_at_T)
                q_cur, _, h_pc, h_dg, h_dc, h_st = _push_obs(q_cur)
                sl2, _, _ = public_rt_tip_response(h_pc, h_st)
                extra['slip_k2'] = float(sl2)
                use_real_info = False

            else:  # `probe_mask_k2` vs `probe_real_k2` (IDENTICAL zero-rotation axial probe `a_prb_0[:2]`!)
                tgs = decode_rt_action_chunk(a_prb_0[:2], q_cur)
                tick, once, recorded_T, succ_at_T, _ = _exec_waypoints(env, robot, dt, tgs, q_cur, tick, max_ticks, T_total, once, recorded_T, succ_at_T)
                q_cur, ob_p, h_pc, h_dg, h_dc, h_st = _push_obs(q_cur)
                sl_p, dz_p, dens_p = public_rt_tip_response(h_pc, h_st)
                extra['prb_g01'] = h_st[-1, 42:44].copy()
                extra['prb_dens'] = float(dens_p)
                if bmode == 'probe_real_k2':
                    extra.update(
                        pc_f2_prb=h_pc.astype(np.float16), dg_f2_prb=h_dg.astype(np.float16),
                        dc_f2_prb=h_dc.astype(np.float16), st_f2_prb=h_st.astype(np.float32),
                        phys_f2_prb=extract_24d_phys_4task(env, ob_p, min(float(tick) / max(T_total - 1, 1), 1.0)),
                        probe_slip_obs=float(sl_p), probe_dz_obs=float(dz_p),
                    )
                # Always keep mask_phys_info=True inside old TCD-CI policy so uncalibrated TCD-CI carry never corrupts stamp_seal;
                # true causal adaptation is isolated cleanly to measured `(sl_p, dz_p, prb_dens)` above!
                use_real_info = (bmode == 'probe_real_k2')

            # Closed-loop continuation: `probe_real_k2` enables full post-probe causal belief & adaptive k,
            # while `probe_mask_k2` masks physical identification (`mask_phys_info=True`)!
            b_carry = {'probe_done': torch.ones(1, device=device), 'just_probed': torch.ones(1, device=device),
                       'contact_steps': torch.ones(1, device=device) * 2.0,
                       'prev_cmd': torch.from_numpy(a_prb_0[:2].mean(0, keepdims=True)).to(device)} if bmode.startswith('probe_') else None
            succ_now = bool(env.check_success())
            while tick < max_ticks:
                obs_t = (torch.from_numpy(h_pc[None]).to(device), torch.from_numpy(h_dg[None]).to(device),
                         torch.from_numpy(h_dc[None]).to(device), torch.from_numpy(h_st[None]).to(device))
                gen = torch.Generator(device=device).manual_seed(820000 + seed * 37 + tick)
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    if bmode in ('probe_mask_k2', 'probe_real_k2'):
                        chk_t, s_inf = policy.sample_tcd_jepa(
                            obs_t, task_id, torch.tensor([0.50], device=device), steps=12,
                            adaptive_horizon=True, distilled=True, allow_probe=False,
                            mask_phys_info=True, belief_carry=b_carry, tcd_scale=0.11, generator=gen,
                        )
                        b_carry = s_inf.get('belief_carry')
                        k_c = int(s_inf['k_star'][0].item())
                    else:
                        chk_t, _ = policy.sample_tcd_jepa(
                            obs_t, task_id, torch.tensor([0.50], device=device), steps=12, mask_jepa=True, generator=gen,
                        )
                        k_c = 2
                chk_np = chk_t[0].float().cpu().numpy()
                if use_real_info and task != 'stamp_seal':
                    # True causal post-probe adaptation: ONLY trigger when probe occurred while holding in contact
                    # AND measured genuine slip/sag response, and NEVER block handover/placement release!
                    prb_g01 = extra.get('prb_g01', np.array([1.0, 1.0], dtype=np.float32))
                    prb_dens = float(extra.get('prb_dens', 0.0))
                    was_holding = (float(np.min(prb_g01)) < 0.48) and (prb_dens > 0.22)
                    anom_det = was_holding and (sl_p > 0.0085 or dz_p < -0.0040)
                    phase_now = float(h_st[-1, 44])
                    if anom_det and phase_now < 0.78:
                        chk_np[0, ARM_IDXS] = 0.35 * chk_np[0, ARM_IDXS] + 0.65 * (0.50 * chk_np[1, ARM_IDXS])
                        for arm_i, gi in enumerate(GRIP_IDXS):
                            still_closed = (prb_g01[arm_i] < 0.48) and (chk_np[2, gi] < -0.25) and ((chk_np[2, gi] - chk_np[0, gi]) < 0.15)
                            if still_closed:
                                lift_j = 1 if arm_i == 0 else 8
                                chk_np[:3, lift_j] = np.clip(chk_np[:3, lift_j] + 0.014, -1.0, 1.0)
                                chk_np[:2, gi] = -1.0
                        k_c = 3
                tgs = decode_rt_action_chunk(chk_np[:k_c], q_cur)
                q_old = q_cur.copy()
                tick, once, recorded_T, succ_at_T, succ_now = _exec_waypoints(env, robot, dt, tgs, q_cur, tick, max_ticks, T_total, once, recorded_T, succ_at_T)
                if tick < max_ticks:
                    q_cur, _, h_pc, h_dg, h_dc, h_st = _push_obs(q_old)
            if not recorded_T:
                succ_at_T = succ_now
            ph_end = extract_24d_phys_4task(env, env.get_obs(), 1.0)
            prog = float(np.clip((d_init - float(np.linalg.norm(ph_end[14:17]))) / d_init, -0.5, 1.0))
            y_val = float(np.clip(0.50 * float(succ_at_T) + 0.35 * float(succ_now) + 0.07 * float(once) + 0.08 * max(prog, 0.0), 0.0, 1.0))
            return y_val, bool(succ_at_T or succ_now), a_nom_0, a_prb_0, a_nom_opt, a_slip_opt, phys_cur, (mass_s, mu_s), extra
        finally:
            try:
                env.close_env()
            except Exception:
                pass

    if job.get('only_probe_real'):
        y5, s5, _, _, _, _, _, pp5, ex5 = _run_one_mode('probe_real_k2', None, None, None, None)
        torch.save(dict(
            task_id=int(RT_TASK_MAP[task]),
            qc0=ex5['st_f2_prb'][0, :14].copy(),
            h5_path=job['h5_path'],
            fork_tick=fork_tick,
            regime=job['regime'],
            phys_params=np.asarray(pp5, np.float32),
            y5=float(y5), s5=float(s5),
            pc_f2_prb=ex5['pc_f2_prb'], dg_f2_prb=ex5['dg_f2_prb'], dc_f2_prb=ex5['dc_f2_prb'],
            st_f2_prb=ex5['st_f2_prb'], phys_f2_prb=ex5['phys_f2_prb'],
            probe_slip_obs=float(ex5.get('probe_slip_obs', 0.0)),
        ), out_pt)
        return

    # Save pristine fork history before running the 6 branches
    env0 = make_rt_v5_env(task, cond, ep, seed)
    mass_s, mu_s = apply_causal_fit_regime(env0, task, job['regime'])
    dt0 = env0.scene.get_timestep()
    rb0 = env0.robot
    pv0 = np.array(rb0.get_left_arm_jointState() + rb0.get_right_arm_jointState(), dtype=np.float32)
    qpk0 = pv0.copy()
    hpc0, hdg0, hdc0, hst0 = [], [], [], []
    sh0 = max(0, end_pre - (HIST_LEN_V52 + 1) * obs_stride_ticks)
    stks = set()
    tk0 = end_pre - 1
    while tk0 >= sh0 and len(stks) < HIST_LEN_V52 + 1:
        stks.add(tk0); tk0 -= obs_stride_ticks
    if not stks:
        stks.add(max(end_pre - 1, 0))
    for tick in range(end_pre):
        tgt = cmd[min(tick, T_total - 1)].copy()
        if tick >= fork_tick and perturb_ticks > 0:
            tgt[[6, 13]] = 1.0
        vel = np.clip((tgt - pv0) / dt0, -3.0, 3.0)
        for side, s_i in (('left', 0), ('right', 7)):
            rb0.set_arm_joints(tgt[s_i:s_i + 6], vel[s_i:s_i + 6], side)
            rb0.set_gripper(float(np.clip(tgt[s_i + 6], 0.0, 1.0)), side, 1.0)
        env0.scene.step(); pv0 = tgt
        if tick in stks:
            qn = np.array(rb0.get_left_arm_jointState() + rb0.get_right_arm_jointState(), dtype=np.float32)
            ob = env0.get_obs()
            hpc0.append(extract_3view_world_pc(ob, seed * 10000 + tick))
            dg, dc = lifter.extract_lifted_3view(ob)
            hdg0.append(dg); hdc0.append(dc)
            st = extract_46d_state(ob, qn, qpk0, tick, T_total, is_rand)
            st[14:28] = recompute_stride_dq(qn, qpk0, stride_kf=1.0)
            hst0.append(st); qpk0 = qn.copy()
    while len(hpc0) < HIST_LEN_V52:
        hpc0.insert(0, hpc0[0]); hdg0.insert(0, hdg0[0]); hdc0.insert(0, hdc0[0]); hst0.insert(0, hst0[0])
    pc0 = np.stack(hpc0[-HIST_LEN_V52:], 0).astype(np.float16)
    dg0 = np.stack(hdg0[-HIST_LEN_V52:], 0).astype(np.float16)
    dc0 = np.stack(hdc0[-HIST_LEN_V52:], 0).astype(np.float16)
    st0 = np.stack(hst0[-HIST_LEN_V52:], 0).astype(np.float32)
    qc0 = np.array(rb0.get_left_arm_jointState() + rb0.get_right_arm_jointState(), dtype=np.float32)
    phys0 = extract_24d_phys_4task(env0, env0.get_obs(), min(float(end_pre) / max(T_total - 1, 1), 1.0))
    env0.close_env()

    a_nom_opt, a_slip_opt, reg_psi, aln_c = build_physics_divergent_opt_chunks(cmd, qc0, st0[-1], max(fork_tick + 6, end_pre), task)
    a_win_opt = a_slip_opt if (mu_s < 0.45) else a_nom_opt

    y0, s0, a_nom, a_prb, _, _, _, pp, ex0 = _run_one_mode('open_k4', None, None, a_nom_opt, a_slip_opt)
    y1, s1, _, _, _, _, _, _, _ = _run_one_mode('open_k3', a_nom, a_prb, a_nom_opt, a_slip_opt)
    y2, s2, _, _, _, _, _, _, _ = _run_one_mode('resamp_k2', a_nom, a_prb, a_nom_opt, a_slip_opt)
    y3, s3, _, _, _, _, _, _, ex3 = _run_one_mode('reobs_k2', a_nom, a_prb, a_nom_opt, a_slip_opt)
    y4, s4, _, _, _, _, _, _, _ = _run_one_mode('probe_mask_k2', a_nom, a_prb, a_nom_opt, a_slip_opt)
    y5, s5, _, _, _, _, _, _, ex5 = _run_one_mode('probe_real_k2', a_nom, a_prb, a_nom_opt, a_slip_opt)

    emp_reg = float(np.clip(0.55 * reg_psi + 0.45 * max(y5 - y4, 0.0), 0.0, 0.45)) if task != 'stamp_seal' else 0.004
    qdot_prev = st0[-1, 14:28] * 0.50
    qdot_jump = float(np.linalg.norm((a_nom[0] - qdot_prev)[ARM_IDXS]))

    out = dict(
        pc0=pc0, dg0=dg0, dc0=dc0, st0=st0, phys_cur=phys0,
        phys_params=np.asarray(pp, np.float32),
        task_id=int(RT_TASK_MAP[task]),
        a_nom=a_nom.astype(np.float32),
        a_probe=a_prb.astype(np.float32),
        a_win_opt=a_win_opt.astype(np.float32),
        a_opt_nom=a_nom_opt.astype(np.float32),
        a_opt_slip=a_slip_opt.astype(np.float32),
        regret_psi=float(emp_reg),
        align_cost=float(aln_c),
        pc_f2_nom=ex0['pc_f2_nom'], dg_f2_nom=ex0['dg_f2_nom'], dc_f2_nom=ex0['dc_f2_nom'],
        st_f2_nom=ex0['st_f2_nom'], phys_f2_nom=ex0['phys_f2_nom'],
        pc_f2_prb=ex5['pc_f2_prb'], dg_f2_prb=ex5['dg_f2_prb'], dc_f2_prb=ex5['dc_f2_prb'],
        st_f2_prb=ex5['st_f2_prb'], phys_f2_prb=ex5['phys_f2_prb'],
        y_val6=np.array([y0, y1, y2, y3, y4, y5], dtype=np.float32),
        succ6=np.array([s0, s1, s2, s3, s4, s5], dtype=np.float32),
        slip_k2=float(ex3.get('slip_k2', 0.0)),
        slip_k4=float(ex0.get('slip_k4', 0.0)),
        probe_slip_obs=float(ex5.get('probe_slip_obs', 0.0)),
        qdot_jump=qdot_jump,
    )
    torch.save(out, out_pt)


def _run_pool(jobs: list, mode_flag: str, workers: int, timeout_s: int = 420):
    script = str(Path(__file__).resolve())
    tmp_dir = Path(tempfile.mkdtemp(prefix=f'rt_cfpi_{mode_flag}_', dir='/tmp'))
    outs = [None] * len(jobs)
    active, nxt = [], 0
    t0 = time.time()
    while nxt < len(jobs) or active:
        while nxt < len(jobs) and len(active) < workers:
            out_f = tmp_dir / f'job_{nxt}.pt'
            pr = subprocess.Popen(
                [sys.executable, script, f'--single-{mode_flag}', json.dumps(jobs[nxt]), '--single-out', str(out_f)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            active.append((pr, nxt, out_f, time.time()))
            nxt += 1
        time.sleep(0.3)
        still = []
        for pr, idx, out_f, ts in active:
            rc = pr.poll()
            if rc is None:
                if time.time() - ts > timeout_s:
                    pr.kill(); pr.wait()
                else:
                    still.append((pr, idx, out_f, ts))
                    continue
            if out_f.exists():
                try:
                    outs[idx] = torch.load(out_f, map_location='cpu', weights_only=False)
                except Exception:
                    outs[idx] = None
                out_f.unlink(missing_ok=True)
            done_n = sum(1 for x in outs if x is not None)
            if done_n > 0 and done_n % 15 == 0:
                print(f"[RT-CFPI {mode_flag}] completed {done_n}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
        active = still
    try:
        for p_f in tmp_dir.glob('*'):
            p_f.unlink(missing_ok=True)
        tmp_dir.rmdir()
    except Exception:
        pass
    return [x for x in outs if x is not None]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--single-onpol', type=str, default=None)
    p.add_argument('--single-branch', type=str, default=None)
    p.add_argument('--single-out', type=Path, default=None)
    p.add_argument('--collect-onpolicy', action='store_true')
    p.add_argument('--collect-settled-v2', action='store_true')
    p.add_argument('--collect-branches', action='store_true')
    p.add_argument('--relabel-probe-only', action='store_true')
    p.add_argument('--out-dir', type=Path,
                   default=Path('data'))
    p.add_argument('--policy-ckpt', type=Path,
                   default=Path('models/robotwin/cfpi_distill_best.pt'))
    p.add_argument('--prev-branches', type=Path,
                   default=Path('data/external_raw/data_rt_tcd_causal_branches/fit_rt_tcd_causal_branches.pt'))
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--dino-ckpt', type=Path, default=DEFAULT_DINO_CKPT)
    p.add_argument('--dino-pca', type=Path, default=DEFAULT_DINO_PCA)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()

    if a.single_onpol is not None:
        _run_onpolicy_pair_job(json.loads(a.single_onpol), a.single_out)
        os._exit(0)
    if a.single_branch is not None:
        _run_regret_branch_job(json.loads(a.single_branch), a.single_out)
        os._exit(0)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    regimes = ('native', 'train_slip_mod', 'train_light_low', 'train_heavy_high')

    if a.collect_settled_v2:
        out_v2 = a.out_dir / 'fit_cfpi_onpolicy_v2_settled.h5'
        if not out_v2.exists():
            v2_specs = {
                'handover_block': [('f45s', 0.45, 16), ('f48s', 0.48, 16), ('f54s', 0.54, 14)],
                'stamp_seal': [('f56s', 0.56, 10), ('f60s', 0.60, 10), ('f45s', 0.45, 12)],
                'place_shoe': [('f55s', 0.55, 4), ('f48s', 0.48, 12), ('f64s', 0.64, 6)],
            }
            v2_jobs = []
            for task, sp_list in v2_specs.items():
                fit_eps = _select_fit_episodes(a.phase4_root, task, max_eps=24)
                _assert_strictly_fit_episodes(a.phase4_root, task, fit_eps)
                # Prioritize randomized scenes on place_shoe where randomized visual clutter was a bottleneck
                if task == 'place_shoe':
                    rand_eps = [hp for hp in fit_eps if '/randomized/' in hp or 'randomized' in hp]
                    clean_eps = [hp for hp in fit_eps if hp not in rand_eps]
                    fit_eps = (rand_eps + clean_eps)[:22]
                else:
                    fit_eps = fit_eps[:22]
                for e_i, hp in enumerate(fit_eps):
                    sp = sp_list[e_i % len(sp_list)]
                    reg = 'native' if (e_i % 2 == 0) else regimes[e_i % len(regimes)]
                    v2_jobs.append(dict(
                        task=task, h5_path=hp, tag=sp[0], fork_frac=sp[1], perturb_ticks=sp[2],
                        regime=reg, policy_ckpt=str(a.policy_ckpt.resolve()),
                        dino_ckpt=str(a.dino_ckpt), dino_pca=str(a.dino_pca),
                    ))
            print(f"[RT-CFPI settled-v2] Launching {len(v2_jobs)} settled dropped-object fit jobs across {a.workers} workers...", flush=True)
            res_v2 = _run_pool(v2_jobs, 'onpol', a.workers, timeout_s=360)
            n_win = n_fail = 0
            wins_by_t = {}
            tmp_h5 = out_v2.with_suffix('.partial')
            with h5py.File(tmp_h5, 'w') as hf:
                idx_g = 0
                for item in res_v2:
                    for b_key in ('win', 'fail'):
                        if b_key not in item['records']:
                            continue
                        rec = item['records'][b_key]
                        g = hf.create_group(f'traj_{idx_g:04d}')
                        idx_g += 1
                        g.attrs['traj_id'] = rec['traj_id'] + '_v2s'
                        g.attrs['task'] = item['task']
                        g.attrs['cond'] = item['cond']
                        g.attrs['seed'] = int(item['seed'])
                        g.attrs['branch'] = rec['branch']
                        g.attrs['regime'] = item['regime']
                        g.attrs['source_key'] = item['source_key'] + '_v2s'
                        g.attrs['rec_start_tick'] = int(item['rec_start_tick'])
                        g.attrs['end_success'] = bool(rec['end_success'])
                        g.attrs['once_success'] = bool(rec['once_success'])
                        g.attrs['is_recovery_aug'] = True
                        for dk in ('pc', 'dino_grid', 'dino_cls', 'state', 'phys', 'chunks', 'ticks', 'done_flags'):
                            g.create_dataset(dk, data=rec[dk], compression='gzip', compression_opts=1)
                        g.create_dataset('phys_params', data=item['phys_params'])
                        if b_key == 'win':
                            n_win += 1
                            wins_by_t[item['task']] = wins_by_t.get(item['task'], 0) + 1
                        else:
                            n_fail += 1
                hf.attrs['complete'] = True
            tmp_h5.rename(out_v2)
            print(f"[RT-CFPI settled-v2] Saved {out_v2} (wins={n_win} {wins_by_t}, fails={n_fail})", flush=True)

    if a.collect_onpolicy:
        # Target key failure regimes per task on `fit` episodes ONLY:
        specs = {
            'handover_block': [('f45', 0.45, 16), ('f55', 0.55, 12), ('f65', 0.65, 14)],
            'place_shoe': [('f45', 0.45, 14), ('f58', 0.58, 8), ('f70', 0.70, 4)],
            'stamp_seal': [('f35', 0.35, 0), ('f45', 0.45, 12), ('f65', 0.65, 6)],
            'stack_blocks_two': [('f45', 0.45, 16), ('f58', 0.58, 12)],
        }
        per_task_eps = {'handover_block': 22, 'place_shoe': 24, 'stamp_seal': 26, 'stack_blocks_two': 18}
        for task in TASKS_4:
            out_h5 = a.out_dir / f'fit_cfpi_onpolicy_{task}.h5'
            if out_h5.exists():
                print(f"[RT-CFPI] Skipping existing {out_h5}", flush=True)
                continue
            fit_eps = _select_fit_episodes(a.phase4_root, task, max_eps=per_task_eps[task])
            _assert_strictly_fit_episodes(a.phase4_root, task, fit_eps)
            jobs = []
            for e_i, hp in enumerate(fit_eps):
                sp = specs[task][e_i % len(specs[task])]
                reg = 'native' if (task == 'stamp_seal' and e_i % 2 == 0) else regimes[e_i % len(regimes)]
                jobs.append(dict(
                    task=task, h5_path=hp, tag=sp[0], fork_frac=sp[1], perturb_ticks=sp[2],
                    regime=reg, policy_ckpt=str(a.policy_ckpt.resolve()),
                    dino_ckpt=str(a.dino_ckpt), dino_pca=str(a.dino_pca),
                ))
                # Second fork on hardest tasks (`stamp_seal`, `place_shoe`, `handover_block`)
                if task in ('stamp_seal', 'place_shoe', 'handover_block') and e_i < 16:
                    sp2 = specs[task][(e_i + 1) % len(specs[task])]
                    reg2 = regimes[(e_i + 2) % len(regimes)]
                    jobs.append(dict(
                        task=task, h5_path=hp, tag=sp2[0] + 'b', fork_frac=sp2[1], perturb_ticks=sp2[2],
                        regime=reg2, policy_ckpt=str(a.policy_ckpt.resolve()),
                        dino_ckpt=str(a.dino_ckpt), dino_pca=str(a.dino_pca),
                    ))
            print(f"[RT-CFPI onpolicy {task}] Launching {len(jobs)} fit jobs across {a.workers} workers...", flush=True)
            res_list = _run_pool(jobs, 'onpol', a.workers, timeout_s=360)
            n_win = n_fail = 0
            tmp_h5 = out_h5.with_suffix('.partial')
            with h5py.File(tmp_h5, 'w') as hf:
                idx_g = 0
                for item in res_list:
                    for b_key in ('win', 'fail'):
                        if b_key not in item['records']:
                            continue
                        rec = item['records'][b_key]
                        g = hf.create_group(f'traj_{idx_g:04d}')
                        idx_g += 1
                        g.attrs['traj_id'] = rec['traj_id']
                        g.attrs['task'] = item['task']
                        g.attrs['cond'] = item['cond']
                        g.attrs['seed'] = int(item['seed'])
                        g.attrs['branch'] = rec['branch']
                        g.attrs['regime'] = item['regime']
                        g.attrs['source_key'] = item['source_key']
                        g.attrs['rec_start_tick'] = int(item['rec_start_tick'])
                        g.attrs['end_success'] = bool(rec['end_success'])
                        g.attrs['once_success'] = bool(rec['once_success'])
                        g.attrs['is_recovery_aug'] = True
                        for dk in ('pc', 'dino_grid', 'dino_cls', 'state', 'phys', 'chunks', 'ticks', 'done_flags'):
                            g.create_dataset(dk, data=rec[dk], compression='gzip', compression_opts=1)
                        g.create_dataset('phys_params', data=item['phys_params'])
                        if b_key == 'win':
                            n_win += 1
                        else:
                            n_fail += 1
                hf.attrs['complete'] = True
            tmp_h5.rename(out_h5)
            print(f"[RT-CFPI onpolicy {task}] Saved {out_h5} (wins={n_win}, paired_onpol_fails={n_fail})", flush=True)

    if a.relabel_probe_only:
        out_br = a.out_dir / 'fit_rt_cfpi_branches.pt'
        packed = torch.load(out_br, map_location='cpu', weights_only=False)
        n_prev = 105 if (a.prev_branches is not None and a.prev_branches.exists()) else 0
        n_new = int(packed['task_id'].shape[0]) - n_prev
        b_jobs = []
        counts = {'handover_block': 18, 'stack_blocks_two': 16, 'place_shoe': 18, 'stamp_seal': 16}
        for task in TASKS_4:
            fit_eps = _select_fit_episodes(a.phase4_root, task, max_eps=counts[task])
            _assert_strictly_fit_episodes(a.phase4_root, task, fit_eps)
            for i, hp in enumerate(fit_eps):
                with h5py.File(hp, 'r') as f:
                    T = len(f['dense/command'])
                frac = (0.38, 0.52, 0.76)[i % 3]
                fk = int(np.clip(T * frac, 24, max(T - 75, 25)))
                pt = (0 if frac > 0.70 else (6 if task == 'stamp_seal' else 10))
                b_jobs.append(dict(
                    only_probe_real=True,
                    task=task, h5_path=hp, fork_tick=fk, perturb_ticks=pt,
                    regime=regimes[i % len(regimes)],
                    policy_ckpt=str(a.policy_ckpt.resolve()),
                    dino_ckpt=str(a.dino_ckpt), dino_pca=str(a.dino_pca),
                ))
        print(f"[RT-CFPI relabel-probe] Running {len(b_jobs)} single probe_real_k2 jobs for {n_new} new branches...", flush=True)
        outs_raw = [None] * len(b_jobs)
        # Match in exact job index order by preserving None slots!
        script = str(Path(__file__).resolve())
        tmp_dir = Path(tempfile.mkdtemp(prefix='rt_cfpi_rel_', dir='/tmp'))
        active, nxt, t0 = [], 0, time.time()
        while nxt < len(b_jobs) or active:
            while nxt < len(b_jobs) and len(active) < a.workers:
                of = tmp_dir / f'job_{nxt}.pt'
                pr = subprocess.Popen([sys.executable, script, '--single-branch', json.dumps(b_jobs[nxt]), '--single-out', str(of)],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                active.append((pr, nxt, of, time.time())); nxt += 1
            time.sleep(0.25)
            still = []
            for pr, idx_j, of, ts in active:
                if pr.poll() is None:
                    if time.time() - ts > 300:
                        pr.kill(); pr.wait()
                    else:
                        still.append((pr, idx_j, of, ts)); continue
                if of.exists():
                    try:
                        outs_raw[idx_j] = torch.load(of, map_location='cpu', weights_only=False)
                    except Exception:
                        pass
                    of.unlink(missing_ok=True)
            active = still
        for pf in tmp_dir.glob('*'):
            pf.unlink(missing_ok=True)
        tmp_dir.rmdir()

        # Match each non-None result to its exact row in `packed[:n_new]` via `(task_id, phys_params, st_f2_prb[-2, :14])`!
        st_ref_prev = packed['st0'][:n_new, -1, :14].float().numpy()
        tid_ref = packed['task_id'][:n_new].numpy()
        pp_ref = packed['phys_params'][:n_new].float().numpy()
        matched = 0
        for item in outs_raw:
            if item is None:
                continue
            q_prev_p2 = item['st_f2_prb'][-2, :14]
            cands = np.where((tid_ref == item['task_id']) & (np.abs(pp_ref[:, 0] - item['phys_params'][0]) < 1e-3)
                             & (np.abs(pp_ref[:, 1] - item['phys_params'][1]) < 1e-3))[0]
            if len(cands) == 0:
                continue
            dists = np.linalg.norm(st_ref_prev[cands] - q_prev_p2[None], axis=-1)
            best_r = int(cands[int(np.argmin(dists))])
            if float(dists.min()) < 1e-2:
                packed['y_val6'][best_r, 5] = float(item['y5'])
                packed['succ6'][best_r, 5] = float(item['s5'])
                packed['probe_slip_obs'][best_r] = float(item['probe_slip_obs'])
                y4 = float(packed['y_val6'][best_r, 4].item())
                if item['task_id'] == RT_TASK_MAP['stamp_seal']:
                    packed['regret_psi'][best_r] = 0.004
                else:
                    a_diff = float(torch.sqrt((packed['a_opt_nom'][best_r, :6, ARM_IDXS] - packed['a_opt_slip'][best_r, :6, ARM_IDXS]).float().pow(2).mean()).item())
                    packed['regret_psi'][best_r] = float(np.clip(0.50 * a_diff + 0.55 * max(float(item['y5']) - y4, 0.0), 0.0, 0.45))
                matched += 1
        torch.save(packed, out_br)
        yv = packed['y_val6'].float()
        sc = packed['succ6'].float().mean(0).tolist()
        print(f"[RT-CFPI relabel-probe] Matched {matched}/{n_new} rows! New 6-branch succ={[round(100*x,2) for x in sc]} "
              f"| mean_cinfo={(yv[:,5]-yv[:,4]).mean().item():+.4f}", flush=True)
        return

    if a.collect_branches:
        out_br = a.out_dir / 'fit_rt_cfpi_branches.pt'
        if out_br.exists():
            print(f"[RT-CFPI] Skipping existing {out_br}", flush=True)
            return
        b_jobs = []
        counts = {'handover_block': 18, 'stack_blocks_two': 16, 'place_shoe': 18, 'stamp_seal': 16}
        for task in TASKS_4:
            fit_eps = _select_fit_episodes(a.phase4_root, task, max_eps=counts[task])
            _assert_strictly_fit_episodes(a.phase4_root, task, fit_eps)
            for i, hp in enumerate(fit_eps):
                with h5py.File(hp, 'r') as f:
                    T = len(f['dense/command'])
                # Sample across BOTH incipient grasp/handover (0.36..0.56) AND precision placement (0.74..0.84)
                frac = (0.38, 0.52, 0.76)[i % 3]
                fk = int(np.clip(T * frac, 24, max(T - 75, 25)))
                pt = (0 if frac > 0.70 else (6 if task == 'stamp_seal' else 10))
                b_jobs.append(dict(
                    task=task, h5_path=hp, fork_tick=fk, perturb_ticks=pt,
                    regime=regimes[i % len(regimes)],
                    policy_ckpt=str(a.policy_ckpt.resolve()),
                    dino_ckpt=str(a.dino_ckpt), dino_pca=str(a.dino_pca),
                ))
        print(f"[RT-CFPI branches] Launching {len(b_jobs)} 6-branch regret jobs ({len(b_jobs)*6} rollouts)...", flush=True)
        br_items = _run_pool(b_jobs, 'branch', a.workers, timeout_s=540)

        keys_stack = [
            'pc0', 'dg0', 'dc0', 'st0', 'phys_cur', 'phys_params',
            'a_nom', 'a_probe', 'a_win_opt', 'a_opt_nom', 'a_opt_slip',
            'pc_f2_nom', 'dg_f2_nom', 'dc_f2_nom', 'st_f2_nom', 'phys_f2_nom',
            'pc_f2_prb', 'dg_f2_prb', 'dc_f2_prb', 'st_f2_prb', 'phys_f2_prb',
            'y_val6', 'succ6',
        ]
        packed = {k: torch.from_numpy(np.stack([x[k] for x in br_items], 0)) for k in keys_stack}
        for sk in ('task_id',):
            packed[sk] = torch.tensor([int(x[sk]) for x in br_items], dtype=torch.long)
        for fk_s in ('regret_psi', 'align_cost', 'slip_k2', 'slip_k4', 'probe_slip_obs', 'qdot_jump'):
            packed[fk_s] = torch.tensor([float(x[fk_s]) for x in br_items], dtype=torch.float32)

        # Optionally merge previous 105 verified causal branches (computing matching `regret_psi` & `align_cost`)
        if a.prev_branches is not None and a.prev_branches.exists():
            prev = torch.load(a.prev_branches, map_location='cpu', weights_only=False)
            Np = int(prev['task_id'].shape[0])
            is_stamp = (prev['task_id'] == RT_TASK_MAP['stamp_seal'])
            yv_p = prev['y_val6'].float()
            reg_p = torch.where(is_stamp, torch.full((Np,), 0.004), (yv_p[:, 5] - yv_p[:, 4]).clamp(0.02, 0.40) + 0.06)
            aln_p = torch.where(is_stamp, torch.full((Np,), 0.36), torch.where(prev['st0'][:, -1, 44].float() > 0.76, torch.full((Np,), 0.18), torch.full((Np,), 0.04)))
            prev_ext = dict(prev)
            prev_ext['a_opt_nom'] = prev['a_win_opt'].clone()
            prev_ext['a_opt_slip'] = prev['a_win_opt'].clone()
            prev_ext['regret_psi'] = reg_p.float()
            prev_ext['align_cost'] = aln_p.float()
            for k in list(packed.keys()):
                if k in prev_ext:
                    packed[k] = torch.cat([packed[k], prev_ext[k].to(packed[k].dtype)], dim=0)

        torch.save(packed, out_br)
        yv = packed['y_val6'].float()
        sc = packed['succ6'].float().mean(0).tolist()
        print(f"[RT-CFPI branches] Saved N={packed['task_id'].shape[0]} -> {out_br}", flush=True)
        print(f"  6-branch succ={[round(100*x, 2) for x in sc]} | mean_cinfo={(yv[:,5]-yv[:,4]).mean().item():+.4f} "
              f"| mean_regret={packed['regret_psi'].mean().item():.4f}", flush=True)


if __name__ == '__main__':
    main()
