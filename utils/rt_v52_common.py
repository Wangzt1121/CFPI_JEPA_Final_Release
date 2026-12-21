"""Shared 100% Public 3-View 3D-Lifted DINOv2-ViT-S/14 + World-Frame RGB-D Fusion
& 46-D Bimanual Proprioception Utilities for OC-CJAD v5.2.

Used IDENTICALLY by:
  - DINOv2 PCA basis fitter (`fit_dinov2_pca.py`)
  - Subprocess-isolated collector (`collect_rt_v52_dino.py`)
  - Multi-stride trainer (`train_rt_oc_cjad_v52.py`)
  - Closed-loop RoboTwin 2.0 evaluator (`eval_rt_oc_cjad_v52.py`)
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from dataset_rt import ARM_DELTA_SCALE
from dinov2_vits14 import DINOv2ViTS14, load_dinov2_vits14
from rt_v5_common import (
    N_PER_VIEW_V5,
    N_POINTS_V5,
    RT_PLANS_ROOT,
    RTR_RUNTIME,
    STATE_DIM_V5,
    TICK_STEP_V5,
    _unproject_cam_world,
    extract_3view_world_pc,
    extract_46d_state,
    make_rt_v5_env,
)

HIST_LEN_V52 = 4
HORIZON_V52 = 16       # 16 waypoints * 15 ticks = 240 ticks (covers 4 full exec_wp=4 steps!)
TICK_STEP_V52 = TICK_STEP_V5
KF_STRIDE_V52 = 30
N_PER_VIEW_V52 = N_PER_VIEW_V5
N_POINTS_V52 = N_POINTS_V5
STATE_DIM_V52 = STATE_DIM_V5
PHYS_DIM_V52 = 24

DINO_GRID_H = 8
DINO_GRID_W = 10
DINO_PATCHES_PER_VIEW = DINO_GRID_H * DINO_GRID_W   # 80
N_DINO_PATCHES = 3 * DINO_PATCHES_PER_VIEW           # 240
DINO_PCA_DIM = 64
DINO_PATCH_DIM = 4 + DINO_PCA_DIM                    # [x_w, y_w, z_w, valid, pca_64] = 68
DINO_CLS_DIM = 384

DEFAULT_DINO_CKPT = Path(
    'data/external_raw/robotwin/dinov2_vits14_pretrain.pth'
)
DEFAULT_DINO_PCA = Path(
    'data/external_raw/robotwin/dinov2_pca64.npz'
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
SHOE_TARGET_QUAT = np.array([0.5, 0.5, -0.5, -0.5], dtype=np.float32)


def _canon_quat(q: np.ndarray) -> np.ndarray:
    """Canonicalize quaternion sign (q[0] >= 0) to eliminate double-cover discontinuity."""
    q = np.asarray(q, dtype=np.float32).copy()
    n = float(np.linalg.norm(q))
    if n > 1e-6:
        q /= n
    if q[0] < 0.0:
        q = -q
    return q


def extract_24d_phys_v52(env, obs: dict, stage_val: float = 0.0) -> np.ndarray:
    """TRAINING-ONLY 24-D canonicalized 6-DoF dual-object + fingertip-offset physical grounding.

    Fixes v5.0/v5.1 quaternion sign ambiguity AND injects the exact `place_shoe` target orientation
    [0.5, 0.5, -0.5, -0.5] into `o1[3:7]` so Stage-1 JEPA learns true 6-DoF placement geometry!
    """
    def _pose7(actor, override_q=None):
        if actor is None:
            return np.zeros(7, dtype=np.float32)
        p = actor.get_pose()
        pos = np.asarray(p.p, dtype=np.float32)
        quat = _canon_quat(override_q if override_q is not None else p.q)
        return np.concatenate([pos, quat], axis=-1)

    if hasattr(env, 'block1') and hasattr(env, 'block2'):
        o0, o1 = _pose7(env.block1), _pose7(env.block2)
    elif hasattr(env, 'shoe'):
        o0 = _pose7(env.shoe)
        mat_actor = getattr(env, 'target_block', getattr(env, 'goal_box', getattr(env, 'mat', None)))
        # Exact RoboTwin place_shoe goal orientation: [0.5, 0.5, -0.5, -0.5]
        o1 = _pose7(mat_actor, override_q=SHOE_TARGET_QUAT)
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


def _unproject_patch_grid_world(cam: dict, gh: int = DINO_GRID_H, gw: int = DINO_GRID_W) -> np.ndarray:
    """Compute world 3D center + validity flag for each cell of an (8, 10) image patch grid.

    Returns array of shape (gh * gw, 4) = [x_w, y_w, z_w, valid].
    """
    depth = cam['depth'].astype(np.float32) / 1000.0
    H, W = depth.shape
    ch = H // gh
    cw = W // gw
    # Crop exact multiple if needed (240 = 8*30, 320 = 10*32 -> exact!)
    d_grid = depth[:gh * ch, :gw * cw].reshape(gh, ch, gw, cw).transpose(0, 2, 1, 3).reshape(gh * gw, ch * cw)

    valid_mask = (d_grid > 0.025) & (d_grid < 1.85)
    valid_cnt = valid_mask.sum(axis=1)
    is_valid = valid_cnt >= max(4, int(0.08 * ch * cw))

    # Median depth of valid pixels per patch (robust to edge depth discontinuities)
    z_med = np.zeros(gh * gw, dtype=np.float32)
    for k in np.flatnonzero(is_valid):
        z_med[k] = float(np.median(d_grid[k, valid_mask[k]]))

    v_centers = (np.arange(gh, dtype=np.float32) + 0.5) * ch
    u_centers = (np.arange(gw, dtype=np.float32) + 0.5) * cw
    uu, vv = np.meshgrid(u_centers, v_centers)
    u_flat = uu.reshape(-1)
    v_flat = vv.reshape(-1)

    pts_w = np.zeros((gh * gw, 3), dtype=np.float32)
    if is_valid.any():
        idx = np.flatnonzero(is_valid)
        pts_w[idx] = _unproject_cam_world(cam, u_flat[idx], v_flat[idx], np.clip(z_med[idx], 0.025, 1.85))
    return np.concatenate([pts_w, is_valid.astype(np.float32)[:, None]], axis=-1)


class DINO3DLifter:
    """Frozen 3-View DINOv2-ViT-S/14 -> 3D-Lifted Semantic Patch Extractor (~7.4ms/step on RTX 4090)."""

    def __init__(self, ckpt_path: Path = DEFAULT_DINO_CKPT, pca_path: Path = DEFAULT_DINO_PCA,
                 device: str = None):
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model: DINOv2ViTS14 = load_dinov2_vits14(str(ckpt_path), device=self.device)
        self.model.eval()
        self.im_mean = torch.from_numpy(IMAGENET_MEAN).to(self.device)
        self.im_std = torch.from_numpy(IMAGENET_STD).to(self.device)

        if pca_path is not None and Path(pca_path).exists():
            d = np.load(pca_path)
            self.pca_mean = torch.from_numpy(d['mean'].astype(np.float32)).to(self.device)   # (384,)
            self.pca_proj = torch.from_numpy(d['proj'].astype(np.float32)).to(self.device)   # (384, 64)
        else:
            self.pca_mean = None
            self.pca_proj = None

    @torch.no_grad()
    def _run_dino_3views(self, cam_list):
        imgs = np.stack([c['rgb'] for c in cam_list], axis=0)  # (3, H, W, 3) uint8
        x = torch.from_numpy(imgs).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(224, 294), mode='bilinear', align_corners=False)
        use_amp = (self.device.type == 'cuda')
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            cls_tok, grid = self.model.forward_features(x)                       # (3,384), (3,384,16,21)
            pooled = F.adaptive_avg_pool2d(grid, (DINO_GRID_H, DINO_GRID_W))     # (3,384,8,10)
        return cls_tok.float(), pooled.float()

    @torch.no_grad()
    def extract_raw_3views(self, obs: dict):
        """Return raw pooled (3, 8, 10, 384) patch features and (3, 384) CLS tokens (float32 numpy)."""
        cams = obs['observation']
        cam_list = (cams['head_camera'], cams['left_camera'], cams['right_camera'])
        cls_tok, pooled = self._run_dino_3views(cam_list)
        return pooled.permute(0, 2, 3, 1).cpu().numpy(), cls_tok.cpu().numpy()

    @torch.no_grad()
    def extract_lifted_3view(self, obs: dict):
        """Return 3D-lifted DINOv2 semantic patches (240, 68) float32 + CLS tokens (3, 384) float32."""
        assert self.pca_mean is not None and self.pca_proj is not None, "PCA basis not loaded!"
        cams = obs['observation']
        cam_list = (cams['head_camera'], cams['left_camera'], cams['right_camera'])
        cls_tok, pooled = self._run_dino_3views(cam_list)
        p_flat = pooled.permute(0, 2, 3, 1).reshape(N_DINO_PATCHES, 384)
        p_pca = ((p_flat - self.pca_mean) @ self.pca_proj).cpu().numpy()          # (240, 64)
        cls_np = cls_tok.cpu().numpy()                                            # (3, 384)

        xyz_v = np.concatenate([_unproject_patch_grid_world(c) for c in cam_list], axis=0)  # (240, 4)
        p_pca *= xyz_v[:, 3:4]
        dino_grid = np.concatenate([xyz_v, p_pca], axis=-1).astype(np.float32)    # (240, 68)
        return dino_grid, cls_np.astype(np.float32)


def recompute_stride_dq(q_now: np.ndarray, q_prev: np.ndarray, stride_kf: int = 1) -> np.ndarray:
    """Rate-normalized joint velocity per 30-tick unit so exec_wp=2 (stride=1) and exec_wp=4 (stride=2) match!"""
    scale = ARM_DELTA_SCALE * float(max(stride_kf, 1))
    return np.clip((q_now - q_prev) / scale, -2.0, 2.0).astype(np.float32)
