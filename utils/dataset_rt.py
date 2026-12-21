"""Unified Multi-Task & Counterfactual RoboTwin 2.0 3D Dataset Loader for OC-CJAD.

Loads into RAM (float16 512x6 head-camera XYZRGB point clouds):
  1. Official `robot_phase4_v1` RoboTwin `replay` split='fit' across all 4 tasks
     (handover_block, place_shoe, stack_blocks_two, stamp_seal) with exact 60-tick
     camera keyframes, 15-tick 14-DoF bimanual action chunks (H=8 -> 120 ticks = 2 keyframes),
     explicit 12-d physical states (for Direct), and same-state counterfactual branch pairs.
  2. Official `robot_phase4_v1` 300 `auxiliary_only` 8-task 3D RGB-D trajectories
     (handover_block, handover_mic, hanging_mug, place_shoe, rotate_qrcode,
     stack_blocks_two, stack_bowls_two, stamp_seal) for self-supervised OC-JEPA world dynamics.

Strictly excludes `development`, `independent`, and `evaluation_reserve.json` seeds!
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import json
from pathlib import Path
import h5py
import numpy as np
import torch

HIST_LEN = 4
HORIZON = 8
TICK_STEP = 15   # 4 steps = 60 ticks = 1 camera keyframe; 8 steps = 120 ticks = 2 camera keyframes
ARM_DELTA_SCALE = 0.75  # rad scaling for 120-tick relative arm deltas -> [-1, 1]

RT_TASK_MAP = {
    'handover_block': 0,
    'place_shoe': 1,
    'stack_blocks_two': 2,
    'stamp_seal': 3,
    'handover_mic': 4,
    'hanging_mug': 5,
    'rotate_qrcode': 6,
    'stack_bowls_two': 7,
}
ARM_IDXS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP_IDXS = [6, 13]


def backproject_replay(f, n_points=512):
    """Backproject camera/rgb + depth_mm + K + uv -> (F, 512, 6) float16 head-cam XYZRGB."""
    rgb = f['camera/rgb'][()]           # (F, H, W, 3) uint8
    depth = f['camera/depth_mm'][()]    # (F, H, W) uint16
    K = f['camera/K'][()]               # (F, 3, 3) float32
    uv = f['camera/uv'][()]             # (F, 1024, 2) uint16 -> (u, v)
    F_n = rgb.shape[0]
    sub = np.linspace(0, uv.shape[1] - 1, n_points, dtype=int)
    uv = uv[:, sub]                     # (F, 512, 2)
    u = np.clip(uv[..., 0].astype(np.int64), 0, rgb.shape[2] - 1)
    v = np.clip(uv[..., 1].astype(np.int64), 0, rgb.shape[1] - 1)
    fi = np.arange(F_n)[:, None]
    z = depth[fi, v, u].astype(np.float32) / 1000.0
    z = np.clip(z, 0.05, 2.5)
    # Note: depth_mm / rgb are half-res (120x160); check whether K matches half-res (cx ~ 80) or full-res (cx ~ 160)
    cx = K[:, 0, 2:3]
    cy = K[:, 1, 2:3]
    fx = K[:, 0, 0:1]
    fy = K[:, 1, 1:2]
    scale_k = 0.5 if float(cx[0, 0]) > 120.0 else 1.0
    fx, fy, cx, cy = fx * scale_k, fy * scale_k, cx * scale_k, cy * scale_k
    x = (u.astype(np.float32) - cx) * z / np.maximum(fx, 1.0)
    y = (v.astype(np.float32) - cy) * z / np.maximum(fy, 1.0)
    c = rgb[fi, v, u].astype(np.float32) / 255.0
    pc = np.concatenate([x[..., None], y[..., None], z[..., None], c], axis=-1)
    return pc.astype(np.float16)


def encode_rt_action_chunk(cmd_targets: np.ndarray, q_cur: np.ndarray) -> np.ndarray:
    """Encode 14-DoF target joint chunk (H, 14) relative to q_cur (14,) into [-1, 1]."""
    out = np.empty_like(cmd_targets, dtype=np.float32)
    out[:, ARM_IDXS] = np.clip((cmd_targets[:, ARM_IDXS] - q_cur[None, ARM_IDXS]) / ARM_DELTA_SCALE, -1.0, 1.0)
    out[:, GRIP_IDXS] = np.clip(cmd_targets[:, GRIP_IDXS] * 2.0 - 1.0, -1.0, 1.0)
    return out


def decode_rt_action_chunk(norm_act: np.ndarray, q_cur: np.ndarray) -> np.ndarray:
    """Decode normalized (H, 14) action chunk back to absolute 14-DoF joint targets."""
    out = np.empty_like(norm_act, dtype=np.float32)
    out[:, ARM_IDXS] = q_cur[None, ARM_IDXS] + norm_act[:, ARM_IDXS] * ARM_DELTA_SCALE
    out[:, GRIP_IDXS] = np.clip((norm_act[:, GRIP_IDXS] + 1.0) * 0.5, 0.0, 1.0)
    return out


class RTTrajectory:
    __slots__ = (
        'traj_id', 'task_id', 'task', 'seed', 'branch', 'source_key', 'F', 'is_aux',
        'pc', 'state', 'cmd_chunks', 'phys', 'contact', 'progress', 'end_success',
        'ticks', 'is_expert_or_recover', 'has_phys',
    )

    def __init__(self, traj_id, task, seed, branch, source_key, pc, state, cmd_chunks,
                 phys, contact, progress, end_success, ticks, is_aux=False,
                 is_expert_or_recover=False, has_phys=True):
        self.traj_id = traj_id
        self.task = task
        self.task_id = RT_TASK_MAP[task]
        self.seed = int(seed) if seed is not None else -1
        self.branch = str(branch or 'aux')
        self.source_key = str(source_key)
        self.F = int(pc.shape[0])
        self.is_aux = bool(is_aux)
        self.pc = pc                  # (F, 512, 6) float16
        self.state = state            # (F, 30) float32: q(14) + dq(14) + phase(1) + is_dual(1)
        self.cmd_chunks = cmd_chunks  # (F, 8, 14) float32 normalized action chunks
        self.phys = phys              # (F, 12) float32 explicit physical state
        self.contact = contact        # (F,) float32 binary contact indicator
        self.progress = progress      # (F,) float32 task progress
        self.end_success = float(end_success)
        self.ticks = ticks            # (F,) int64
        self.is_expert_or_recover = bool(is_expert_or_recover)
        self.has_phys = bool(has_phys)

    def window(self, fi: int):
        idx = np.clip(np.arange(fi - HIST_LEN + 1, fi + 1), 0, self.F - 1)
        return self.pc[idx], self.state[idx]


def load_robotwin_dataset(phase4_root: Path, split='fit', include_aux=True,
                          tasks=('handover_block', 'place_shoe', 'stack_blocks_two', 'stamp_seal')):
    roots = {
        1: phase4_root / 'high_value_20261119',
        2: phase4_root / 'robot_phase2',
        3: phase4_root / 'robot_phase3',
        4: phase4_root / 'robot_phase4',
    }
    manifest = phase4_root / 'robot_phase4' / 'manifest.jsonl'
    rows = [json.loads(l) for l in manifest.open(encoding='utf-8')]

    trajs = []
    id_to_idx = {}

    for r in rows:
        if r.get('platform') != 'RoboTwin':
            continue
        sp = r.get('split')
        kind = r.get('kind')
        task = r.get('task')
        if sp == split and kind == 'replay' and task in tasks:
            fp = roots[int(r['generation'])] / r['path']
            if not fp.exists():
                continue
            with h5py.File(fp, 'r') as f:
                pc = backproject_replay(f, n_points=512)
                ticks = f['camera/tick'][()].astype(np.int64)
                cmd = f['dense/command'][()].astype(np.float32)
                obj_pose = f['dense/object_pose'][()].astype(np.float32)  # (T, 2, 7)
                dist = f['dense/distance_m'][()].astype(np.float32)
                imp = f['dense/impulse'][()].astype(np.float32)           # (T, 2, 2)
                stage = f['dense/stage'][()].astype(np.float32)
                succ = f['dense/success'][()].astype(bool)

            F_n = len(ticks)
            T_d = len(cmd)
            tk_c = np.clip(ticks, 0, T_d - 1)
            q_k = cmd[tk_c]                                               # (F, 14)
            q_prev = cmd[np.clip(tk_c - 60, 0, T_d - 1)]
            dq_k = np.clip((q_k - q_prev) / ARM_DELTA_SCALE, -2.0, 2.0)
            phase = (tk_c.astype(np.float32) / max(T_d - 1, 1))[:, None]
            task_flag = np.ones((F_n, 1), dtype=np.float32)
            state = np.concatenate([q_k, dq_k, phase, task_flag], axis=-1).astype(np.float32)  # (F, 30)

            # Action chunks: 8 waypoints spaced by TICK_STEP=15 ticks starting from ticks[i]
            chunks = np.empty((F_n, HORIZON, 14), dtype=np.float32)
            for i in range(F_n):
                t0 = int(tk_c[i])
                t_idx = np.clip(t0 + np.arange(1, HORIZON + 1) * TICK_STEP, 0, T_d - 1)
                chunks[i] = encode_rt_action_chunk(cmd[t_idx], q_k[i])

            # 12-D explicit physical state at keyframes
            d0 = float(dist[0])
            prog = np.clip((d0 - dist[tk_c]) * 4.0, -1.0, 2.0).astype(np.float32)
            imp_max = imp[tk_c].max(axis=(1, 2))
            contact = (imp_max > 1e-3).astype(np.float32)
            o0 = obj_pose[tk_c, 0, :7]                                    # (F, 7)
            phys = np.concatenate([
                o0,
                dist[tk_c, None],
                np.tanh(imp_max[:, None] * 5.0),
                (stage[tk_c, None] / 7.0),
                q_k[:, GRIP_IDXS],
            ], axis=-1).astype(np.float32)                                # (F, 12)

            end_succ = bool(r.get('end'))
            branch = r.get('branch') or 'expert'
            is_exp = end_succ and (branch in ('expert', 'early', 'late', 'close', 'close8', 'close12'))
            idx = len(trajs)
            trajs.append(RTTrajectory(
                traj_id=r['id'], task=task, seed=r.get('seed'), branch=branch,
                source_key=r.get('source_group') or f"{task}/{r.get('seed')}",
                pc=pc, state=state, cmd_chunks=chunks, phys=phys, contact=contact,
                progress=prog, end_success=end_succ, ticks=tk_c, is_aux=False,
                is_expert_or_recover=is_exp, has_phys=True
            ))
            id_to_idx[r['id']] = idx

        elif include_aux and sp == 'auxiliary_only' and kind in ('public_rgbd', 'rgbd') and task in RT_TASK_MAP:
            fp = roots[int(r['generation'])] / r['path']
            if not fp.exists():
                continue
            with h5py.File(fp, 'r') as f:
                if 'pointcloud' not in f:
                    continue
                pc_raw = f['pointcloud'][()]                              # (T, 1024, 6)
                q_raw = (f['q'][()] if 'q' in f else f['state'][()]).astype(np.float32)
                act_raw = f['action'][()].astype(np.float32)
            # Subsample frames to ~60-frame equivalent spacing (~every 4 frames -> ~55-75 keyframes)
            step_f = max(len(pc_raw) // 64, 1)
            kf = np.arange(0, len(pc_raw), step_f)
            sub_p = np.linspace(0, pc_raw.shape[1] - 1, 512, dtype=int)
            pc = pc_raw[kf][:, sub_p].astype(np.float16)
            F_n = len(kf)
            T_r = len(q_raw)
            q_k = q_raw[kf]
            q_prev = q_raw[np.clip(kf - step_f, 0, T_r - 1)]
            dq_k = np.clip((q_k - q_prev) / ARM_DELTA_SCALE, -2.0, 2.0)
            phase = (kf.astype(np.float32) / max(T_r - 1, 1))[:, None]
            state = np.concatenate([q_k, dq_k, phase, np.ones((F_n, 1), np.float32)], axis=-1).astype(np.float32)

            chunks = np.empty((F_n, HORIZON, 14), dtype=np.float32)
            sub_dt = max(step_f // 4, 1)
            for i in range(F_n):
                t0 = int(kf[i])
                t_idx = np.clip(t0 + np.arange(1, HORIZON + 1) * sub_dt, 0, T_r - 1)
                chunks[i] = encode_rt_action_chunk(act_raw[t_idx], q_k[i])

            idx = len(trajs)
            trajs.append(RTTrajectory(
                traj_id=r['id'], task=task, seed=None, branch='aux',
                source_key=f'aux/{task}/{idx}', pc=pc, state=state, cmd_chunks=chunks,
                phys=np.zeros((F_n, 12), np.float32), contact=np.zeros((F_n,), np.float32),
                progress=np.linspace(0.0, 1.0, F_n, dtype=np.float32), end_success=1.0,
                ticks=kf.astype(np.int64), is_aux=True, is_expert_or_recover=False, has_phys=False
            ))

    # Load verified RoboTwin counterfactual pairs from counterfactual_pairs.jsonl
    cf_pairs_all = []
    cf_pairs_outcome = []
    cf_path = phase4_root / 'robot_phase4' / 'counterfactual_pairs.jsonl'
    with cf_path.open(encoding='utf-8') as f:
        for line in f:
            p = json.loads(line)
            if p.get('platform') != 'RoboTwin' or p.get('split') != split or not p.get('usable'):
                continue
            ia = id_to_idx.get(p['reference_id'])
            ib = id_to_idx.get(p['alternative_id'])
            if ia is None or ib is None:
                continue
            ta, tb = trajs[ia], trajs[ib]
            cam_t = int(p.get('camera_tick', p.get('decision_tick', 0)))
            fa = int(np.clip(np.searchsorted(ta.ticks, cam_t), 0, ta.F - 2))
            fb = int(np.clip(np.searchsorted(tb.ticks, cam_t), 0, tb.F - 2))
            cf_pairs_all.append((ia, fa, ib, fb))
            if ta.end_success != tb.end_success:
                if ta.end_success > tb.end_success:
                    cf_pairs_outcome.append((ia, fa, ib, fb))
                else:
                    cf_pairs_outcome.append((ib, fb, ia, fa))

    return trajs, cf_pairs_all, cf_pairs_outcome


class RoboTwinMultiTaskDataset:
    def __init__(self, trajs, cf_pairs_all, cf_pairs_outcome, policy_tasks=('handover_block', 'place_shoe', 'stack_blocks_two')):
        self.trajs = trajs
        self.policy_samples = []
        self.wm_samples_all = []
        self.wm_samples_phys = []

        for idx, tr in enumerate(trajs):
            for fi in range(tr.F - 1):
                self.wm_samples_all.append((idx, fi))
                if tr.has_phys:
                    self.wm_samples_phys.append((idx, fi))
                if tr.is_expert_or_recover and tr.task in policy_tasks:
                    self.policy_samples.append((idx, fi))

        self.policy_samples = np.asarray(self.policy_samples, dtype=np.int32)
        self.wm_samples_all = np.asarray(self.wm_samples_all, dtype=np.int32)
        self.wm_samples_phys = np.asarray(self.wm_samples_phys, dtype=np.int32)
        self.cf_pairs_all = np.asarray(cf_pairs_all, dtype=np.int32)
        self.cf_pairs_outcome = np.asarray(cf_pairs_outcome, dtype=np.int32)

    def _collate(self, items, device, augment=False):
        B = len(items)
        pc0 = np.empty((B, HIST_LEN, 512, 6), np.float32)
        st0 = np.empty((B, HIST_LEN, 30), np.float32)
        pc1 = np.empty((B, HIST_LEN, 512, 6), np.float32)
        st1 = np.empty((B, HIST_LEN, 30), np.float32)
        pc2 = np.empty((B, HIST_LEN, 512, 6), np.float32)
        st2 = np.empty((B, HIST_LEN, 30), np.float32)
        act = np.empty((B, HORIZON, 14), np.float32)
        phys_cur = np.empty((B, 12), np.float32)
        phys_fut = np.empty((B, 2, 12), np.float32)
        labels = np.empty((B, 5), np.float32)
        has_phys = np.empty((B,), np.float32)
        task_id = np.empty((B,), np.int64)

        for i, (idx, fi) in enumerate(items):
            tr = self.trajs[idx]
            f1 = min(fi + 1, tr.F - 1)
            f2 = min(fi + 2, tr.F - 1)
            pc0[i], st0[i] = tr.window(fi)
            pc1[i], st1[i] = tr.window(f1)
            pc2[i], st2[i] = tr.window(f2)
            act[i] = tr.cmd_chunks[fi]
            phys_cur[i] = tr.phys[fi]
            phys_fut[i, 0] = tr.phys[f1]
            phys_fut[i, 1] = tr.phys[f2]
            labels[i] = (tr.end_success, tr.contact[f1], tr.contact[f2], tr.progress[f1], tr.progress[f2])
            has_phys[i] = 1.0 if tr.has_phys else 0.0
            task_id[i] = tr.task_id

        out = {
            'pc0': torch.from_numpy(pc0).to(device, non_blocking=True),
            'st0': torch.from_numpy(st0).to(device, non_blocking=True),
            'pc4': torch.from_numpy(pc1).to(device, non_blocking=True),
            'st4': torch.from_numpy(st1).to(device, non_blocking=True),
            'pc8': torch.from_numpy(pc2).to(device, non_blocking=True),
            'st8': torch.from_numpy(st2).to(device, non_blocking=True),
            'act': torch.from_numpy(act).to(device, non_blocking=True),
            'phys_cur': torch.from_numpy(phys_cur).to(device, non_blocking=True),
            'phys_fut': torch.from_numpy(phys_fut).to(device, non_blocking=True),
            'labels': torch.from_numpy(labels).to(device, non_blocking=True),
            'has_phys': torch.from_numpy(has_phys).to(device, non_blocking=True),
            'task_id': torch.from_numpy(task_id).to(device, non_blocking=True),
        }
        if augment:
            out['pc0'][..., :3] += torch.randn_like(out['pc0'][..., :3]) * 0.002
            out['pc0'][..., 3:6] = (out['pc0'][..., 3:6] + torch.randn_like(out['pc0'][..., 3:6]) * 0.02).clamp(0.0, 1.0)
        return out

    def sample_policy(self, batch_size, rng, device, augment=True):
        sel = rng.integers(0, len(self.policy_samples), size=batch_size)
        return self._collate(self.policy_samples[sel], device, augment=augment)

    def sample_wm(self, batch_size, rng, device, phys_only=False, augment=True):
        pool = self.wm_samples_phys if phys_only else self.wm_samples_all
        sel = rng.integers(0, len(pool), size=batch_size)
        return self._collate(pool[sel], device, augment=augment)

    def sample_cf_pairs(self, batch_size, rng, device, outcome_only=False, augment=True):
        pool = self.cf_pairs_outcome if outcome_only else self.cf_pairs_all
        sel = rng.integers(0, len(pool), size=batch_size)
        pairs = pool[sel]
        b1 = self._collate([(int(a), int(fa)) for a, fa, _, _ in pairs], device, augment=augment)
        b2 = self._collate([(int(b), int(fb)) for _, _, b, fb in pairs], device, augment=False)
        b2['pc0'] = b1['pc0'].clone()
        b2['st0'] = b1['st0'].clone()
        return b1, b2
