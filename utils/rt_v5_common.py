"""Shared 100% Public 3-View World-Frame RGB-D Fusion & 46-D Bimanual Proprioception Utilities
for OC-CJAD v5 (used identically by collector, trainer, and closed-loop RoboTwin evaluator).
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import importlib
import os
import sys
from pathlib import Path
import numpy as np
import yaml

from dataset_rt import ARM_DELTA_SCALE, ARM_IDXS, GRIP_IDXS, RT_TASK_MAP

RTR_RUNTIME = Path('data/external_raw/rt_randomized_runtime')
RT_PLANS_ROOT = Path('data/external_raw/robotwin')

HIST_LEN_V5 = 4
HORIZON_V5 = 12       # 12 waypoints * 15 ticks = 180 ticks = 6 dense 30-tick keyframes
TICK_STEP_V5 = 15
KF_STRIDE_V5 = 30     # 2x finer temporal resolution than v4's 60-tick keyframes!
N_PER_VIEW_V5 = 512   # 512 head + 512 left-wrist + 512 right-wrist = 1,536 world-frame points
N_POINTS_V5 = 3 * N_PER_VIEW_V5
STATE_DIM_V5 = 46     # q(14) + dq(14) + left_endpose(7) + right_endpose(7) + grippers(2) + phase(1) + is_rand(1)
PHYS_DIM_V5 = 24      # obj0(7) + obj1(7) + (obj0-obj1)(3) + (ltcp-obj0)(3) + (rtcp-obj0)(3) + stage(1)


def _unproject_cam_world(cam: dict, u: np.ndarray, v: np.ndarray, z_m: np.ndarray) -> np.ndarray:
    """Exact OpenCV depth -> World 3D coordinates via extrinsic_cv (X_cv = R @ X_w + t)."""
    K = cam['intrinsic_cv']
    E = cam['extrinsic_cv']
    R = E[:3, :3].astype(np.float32)
    t = E[:3, 3].astype(np.float32)
    x_cv = (u.astype(np.float32) - float(K[0, 2])) * z_m / max(float(K[0, 0]), 1.0)
    y_cv = (v.astype(np.float32) - float(K[1, 2])) * z_m / max(float(K[1, 1]), 1.0)
    pts_cv = np.column_stack((x_cv, y_cv, z_m))
    return (pts_cv - t[None]) @ R


def _extract_single_view_world(cam: dict, view_id: int, rng: np.random.Generator,
                               n_pts: int = N_PER_VIEW_V5) -> np.ndarray:
    """Extract 512x7 [x_w, y_w, z_w, r, g, b, view_id] from a single D435 camera."""
    rgb = cam['rgb'].astype(np.float32) / 255.0
    depth = cam['depth'].astype(np.float32) / 1000.0  # meters
    H, W = depth.shape

    if view_id == 0:
        # Head camera: workspace band 0.25m..1.35m; allocate 256 chromatic salient + 256 stratified
        valid = (depth > 0.25) & (depth < 1.35)
        valid_idx = np.flatnonzero(valid)
        if len(valid_idx) == 0:
            valid_idx = np.flatnonzero(depth > 0.02)
        if len(valid_idx) == 0:
            out = np.zeros((n_pts, 7), dtype=np.float32)
            out[:, 6] = float(view_id)
            return out
        sat = rgb.max(axis=-1) - rgb.min(axis=-1)
        sal_idx = np.flatnonzero(valid & (sat > 0.16))
        if len(sal_idx) < 32:
            sal_idx = np.flatnonzero(valid & (sat > 0.10))
        n_sal = n_pts // 2
        if len(sal_idx) > 0:
            k_sal = min(n_sal, len(sal_idx))
            c1 = rng.choice(sal_idx, size=k_sal, replace=False)
            if k_sal < n_sal:
                c1 = np.concatenate([c1, rng.choice(sal_idx, size=n_sal - k_sal, replace=True)])
            c2 = rng.choice(valid_idx, size=n_pts - n_sal, replace=(len(valid_idx) < (n_pts - n_sal)))
            chosen = np.concatenate([c1, c2])
        else:
            chosen = rng.choice(valid_idx, size=n_pts, replace=(len(valid_idx) < n_pts))
    else:
        # Wrist cameras (left=1, right=2): focus on close-range fingertip contact zone (0.03m..0.75m)!
        valid = (depth > 0.03) & (depth < 0.80)
        valid_idx = np.flatnonzero(valid)
        if len(valid_idx) == 0:
            valid_idx = np.flatnonzero((depth > 0.02) & (depth < 1.50))
        if len(valid_idx) == 0:
            out = np.zeros((n_pts, 7), dtype=np.float32)
            out[:, 6] = float(view_id)
            return out
        # 256 ultra-close contact points (<0.38m) + 256 wrist context points (<0.80m)
        close_idx = np.flatnonzero((depth > 0.03) & (depth < 0.38))
        n_close = n_pts // 2
        if len(close_idx) >= 16:
            k_c = min(n_close, len(close_idx))
            c1 = rng.choice(close_idx, size=k_c, replace=False)
            if k_c < n_close:
                c1 = np.concatenate([c1, rng.choice(close_idx, size=n_close - k_c, replace=True)])
            c2 = rng.choice(valid_idx, size=n_pts - n_close, replace=(len(valid_idx) < (n_pts - n_close)))
            chosen = np.concatenate([c1, c2])
        else:
            chosen = rng.choice(valid_idx, size=n_pts, replace=(len(valid_idx) < n_pts))

    v, u = np.unravel_index(chosen, (H, W))
    z_m = np.clip(depth[v, u], 0.02, 2.0)
    pts_w = _unproject_cam_world(cam, u, v, z_m)
    cols = rgb[v, u]
    vcol = np.full((n_pts, 1), float(view_id), dtype=np.float32)
    return np.concatenate([pts_w, cols, vcol], axis=-1).astype(np.float32)


def extract_3view_world_pc(obs: dict, seed_val: int) -> np.ndarray:
    """100% PUBLIC 3-View World-Frame Fused Point Cloud (1536, 7) float32."""
    rng = np.random.default_rng(seed_val)
    cams = obs['observation']
    p_h = _extract_single_view_world(cams['head_camera'], 0, rng, N_PER_VIEW_V5)
    p_l = _extract_single_view_world(cams['left_camera'], 1, rng, N_PER_VIEW_V5)
    p_r = _extract_single_view_world(cams['right_camera'], 2, rng, N_PER_VIEW_V5)
    return np.concatenate([p_h, p_l, p_r], axis=0)


def extract_46d_state(obs: dict, q_now: np.ndarray, q_prev: np.ndarray,
                      tick: int, T_total: int, is_rand: float) -> np.ndarray:
    """100% PUBLIC 46-D Bimanual Proprioception: q(14) + dq(14) + l_ep(7) + r_ep(7) + grips(2) + phase(1) + rand(1)."""
    ep = obs['endpose']
    dq = np.clip((q_now - q_prev) / ARM_DELTA_SCALE, -2.0, 2.0)
    l_ep = np.asarray(ep['left_endpose'], dtype=np.float32)[:7]
    r_ep = np.asarray(ep['right_endpose'], dtype=np.float32)[:7]
    grips = np.array([float(ep['left_gripper']), float(ep['right_gripper'])], dtype=np.float32)
    phase = np.array([min(float(tick) / max(T_total - 1, 1), 1.0), float(is_rand)], dtype=np.float32)
    return np.concatenate([q_now.astype(np.float32), dq.astype(np.float32), l_ep, r_ep, grips, phase], axis=-1)


def extract_24d_phys(env, obs: dict, stage_val: float = 0.0) -> np.ndarray:
    """TRAINING-ONLY 24-D dual-object + fingertip-offset physical grounding (never used at test time!)."""
    def _pose7(actor):
        if actor is None:
            return np.zeros(7, dtype=np.float32)
        p = actor.get_pose()
        return np.concatenate([np.asarray(p.p, dtype=np.float32), np.asarray(p.q, dtype=np.float32)])

    if hasattr(env, 'block1') and hasattr(env, 'block2'):
        o0, o1 = _pose7(env.block1), _pose7(env.block2)
    elif hasattr(env, 'shoe'):
        o0 = _pose7(env.shoe)
        o1 = _pose7(getattr(env, 'target_block', getattr(env, 'goal_box', getattr(env, 'mat', None))))
    elif hasattr(env, 'box'):
        o0 = _pose7(env.box)
        o1 = np.zeros(7, dtype=np.float32)
    elif hasattr(env, 'seal'):
        o0 = _pose7(env.seal)
        o1 = np.zeros(7, dtype=np.float32)
    else:
        o0 = o1 = np.zeros(7, dtype=np.float32)

    ltcp = np.asarray(obs['endpose']['left_endpose'][:3], dtype=np.float32)
    rtcp = np.asarray(obs['endpose']['right_endpose'][:3], dtype=np.float32)
    rel_o = o0[:3] - o1[:3]
    l_off = ltcp - o0[:3]
    r_off = rtcp - o0[:3]
    return np.concatenate([o0, o1, rel_o, l_off, r_off, [float(stage_val)]], axis=-1).astype(np.float32)


def make_rt_v5_env(task: str, cond: str, ep: int, seed: int):
    """Create live RoboTwin 2.0 env inside `rt_randomized_runtime` with exact clean/randomized config.

    Uses SAPIEN's fast deterministic Vulkan rasterizer ('default' shader) identically across data
    collection and closed-loop evaluation, avoiding 32-spp OIDN raytracing bottlenecks and crashes.
    """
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

    class FastReplayRobot(Robot):
        def set_planner(self, scene=None):
            self.communication_flag = False
        def _plan_grip(self, now_val, target_val, n=25):
            p = np.linspace(float(now_val), float(target_val), n)
            return dict(num_step=n, per_step=float((target_val - now_val) / max(n, 1)), result=p)
        def left_plan_grippers(self, now_val, target_val):
            return self._plan_grip(now_val, target_val)
        def right_plan_grippers(self, now_val, target_val):
            return self._plan_grip(now_val, target_val)

    base.Robot = FastReplayRobot
    path = Path('assets/embodiments/aloha-agilex')
    robot_cfg = yaml.safe_load((path / 'config.yml').read_text())
    cfg_file = Path(f'env_cfg/task_config/demo_{cond}.yml')
    if not cfg_file.exists():
        cfg_file = Path('env_cfg/task_config/demo_clean.yml')
    cfg = yaml.safe_load(cfg_file.read_text())
    cfg.update(task_name=task, seed=seed, now_ep_num=ep, need_plan=False, dual_arm=True,
               dual_arm_embodied=True, left_robot_file=str(path), right_robot_file=str(path),
               left_embodiment_config=robot_cfg, right_embodiment_config=robot_cfg,
               save_data=False, render_freq=0)
    cfg['data_type'].update(depth=True, rgb=True, pointcloud=False, endpose=True, qpos=True)
    env = getattr(importlib.import_module('envs.' + task), task)()
    env.setup_demo(**cfg)
    # Prune unused static cameras (e.g. front_camera) to keep only head + left/right wrist cameras (25% faster!)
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
    return env
