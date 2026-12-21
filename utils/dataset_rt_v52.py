"""Multi-Stride Mat-Safe 3-View 3D-Lifted DINOv2 + World-Frame RGB-D Dataset Loader for OC-CJAD v5.2.

Key v5.2 breakthroughs (shared IDENTICALLY by all 5 models for strict fairness):
  1. 3-View 3D-Lifted DINOv2-ViT-S/14 Semantic Patch Grid (`240 x 68`) + View CLS (`3 x 384`)
     alongside 1,536-pt millimeter world-frame point clouds.
  2. Multi-Stride Temporal Cadence Sampling (`hist_stride in {1, 2}` = 30-tick & 60-tick) with
     rate-normalized velocity `dq` AND explicit `dt_stride` scalar -> BOTH `exec_wp=2` AND `exec_wp=4`
     are 100% in-distribution!
  3. Mat-Safe Object-Aware 3D Domain Randomization:
     - REMOVES v5.1's low-Z tabletop recoloring bug that erased `place_shoe`'s 1 cm target shoe-mat!
     - Preserves consistent +/-3.5 cm global table Z-shift across pc, dino_grid, TCPs, and phys!
     - Applies online-only moderate lighting, non-mat clutter injection, and DINO patch dropout/noise
       while keeping EMA future targets 100% clean (`Asymmetric DINO-CI-JEPA`)!
  4. 6-DoF Orientation-Aware Pure-Outcome Progress (4 horizons: +30, +60, +120, +180 ticks -> 6-d labels).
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

from dataset_rt import ARM_DELTA_SCALE, RT_TASK_MAP
from rt_v52_common import (
    DINO_CLS_DIM,
    DINO_PATCH_DIM,
    HIST_LEN_V52,
    HORIZON_V52,
    N_DINO_PATCHES,
    N_PER_VIEW_V52,
    N_POINTS_V52,
    PHYS_DIM_V52,
    STATE_DIM_V52,
)


class RTTrajectoryV52:
    __slots__ = (
        'traj_id', 'task', 'task_id', 'cond', 'seed', 'branch', 'source_key', 'F',
        'pc', 'dino_grid', 'dino_cls', 'state', 'phys', 'chunks', 'ticks', 'rec_start_tick',
        'end_success', 'once_success', 'is_recovery_aug', 'progress',
    )

    def __init__(self, traj_id, task, cond, seed, branch, source_key,
                 pc, dino_grid, dino_cls, state, phys, chunks, ticks, rec_start_tick,
                 end_success, once_success, is_recovery_aug):
        self.traj_id = str(traj_id)
        self.task = str(task)
        self.task_id = RT_TASK_MAP[task]
        self.cond = str(cond)
        self.seed = int(seed)
        self.branch = str(branch)
        self.source_key = str(source_key)
        self.F = int(pc.shape[0])
        self.pc = pc                  # (F, 1536, 7) float16
        self.dino_grid = dino_grid    # (F, 240, 68) float16
        self.dino_cls = dino_cls      # (F, 3, 384) float16
        self.state = state            # (F, 46) float32
        self.phys = phys              # (F, 24) float32
        self.chunks = chunks          # (F, 16, 14) float32
        self.ticks = ticks            # (F,) int32
        self.rec_start_tick = int(rec_start_tick)
        self.end_success = float(end_success)
        self.once_success = float(once_success)
        self.is_recovery_aug = bool(is_recovery_aug)

        # 6-DoF Orientation-Aware Pure-Outcome Progress (fixes place_shoe yaw blindness!)
        d_obj = np.linalg.norm(phys[:, 14:17], axis=-1)
        d0 = float(d_obj[0]) if len(d_obj) > 0 else 0.0
        stage_p = phys[:, 23]
        raw_prog = (d0 - d_obj) * 2.5 + stage_p * 0.8
        if self.task == 'place_shoe' and len(phys) > 0:
            q_dot = np.abs(np.sum(phys[:, 3:7] * phys[:, 10:14], axis=-1))
            raw_prog = raw_prog + (q_dot - float(q_dot[0])) * 1.4
        sign_mult = 1.0 if end_success > 0.5 else 0.25
        self.progress = np.clip(raw_prog * sign_mult, -1.0, 2.5).astype(np.float32)

    def window(self, fi: int, stride: int = 1):
        """Extract 4-frame history at stride in {1, 2} with exact rate-normalized velocity dq!"""
        s = max(int(stride), 1)
        offsets = np.arange(-(HIST_LEN_V52 - 1), 1) * s
        idx = np.clip(fi + offsets, 0, self.F - 1)
        pc_w = self.pc[idx]
        dg_w = self.dino_grid[idx]
        dc_w = self.dino_cls[idx]
        st_w = self.state[idx].copy()

        # Recompute rate-normalized dq per 30-tick unit for stride > 1 so exec_wp=2 and exec_wp=4 align!
        if s > 1:
            for k in range(HIST_LEN_V52):
                cur_i = int(idx[k])
                prev_i = max(cur_i - s, 0)
                dt_k = max(cur_i - prev_i, 1)
                q_cur = self.state[cur_i, :14]
                q_prv = self.state[prev_i, :14]
                st_w[k, 14:28] = np.clip((q_cur - q_prv) / (ARM_DELTA_SCALE * float(dt_k)), -2.0, 2.0)
        return pc_w, dg_w, dc_w, st_w


def load_rt_v52_split(data_dir: Path, split: str, phase4_root: Path = None):
    trajs = []
    id_to_idx = {}
    by_source = {}
    for fp in sorted(data_dir.glob(f'{split}_*.h5')):
        with h5py.File(fp, 'r') as hf:
            if not hf.attrs.get('complete', False):
                continue
            for gk in sorted(hf.keys()):
                g = hf[gk]
                tr = RTTrajectoryV52(
                    traj_id=g.attrs['traj_id'], task=g.attrs['task'], cond=g.attrs['cond'],
                    seed=g.attrs['seed'], branch=g.attrs['branch'], source_key=g.attrs['source_key'],
                    pc=g['pc'][()], dino_grid=g['dino_grid'][()], dino_cls=g['dino_cls'][()],
                    state=g['state'][()], phys=g['phys'][()],
                    chunks=g['chunks'][()], ticks=g['ticks'][()],
                    rec_start_tick=g.attrs['rec_start_tick'],
                    end_success=bool(g.attrs['end_success']),
                    once_success=bool(g.attrs['once_success']),
                    is_recovery_aug=bool(g.attrs['is_recovery_aug']),
                )
                idx = len(trajs)
                trajs.append(tr)
                id_to_idx[tr.traj_id] = idx
                by_source.setdefault(tr.source_key, []).append(idx)

    cf_all, cf_out = [], []
    if phase4_root is not None:
        cf_path = phase4_root / 'robot_phase4' / 'counterfactual_pairs.jsonl'
        if cf_path.exists():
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
                    ct = int(p.get('camera_tick', p.get('decision_tick', 0)))
                    fa = int(np.clip(np.searchsorted(ta.ticks, ct), 0, ta.F - 2))
                    fb = int(np.clip(np.searchsorted(tb.ticks, ct), 0, tb.F - 2))
                    cf_all.append((ia, fa, ib, fb))
                    if ta.end_success != tb.end_success:
                        cf_out.append((ia, fa, ib, fb) if ta.end_success > tb.end_success else (ib, fb, ia, fa))

    for skey, idxs in by_source.items():
        if len(idxs) < 2:
            continue
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                ia, ib = idxs[i], idxs[j]
                ta, tb = trajs[ia], trajs[ib]
                if ta.cond != tb.cond:
                    continue
                ct = max(ta.rec_start_tick, tb.rec_start_tick)
                if ct <= 0:
                    ct = int(min(ta.ticks[-1], tb.ticks[-1]) * 0.55)
                fa = int(np.clip(np.searchsorted(ta.ticks, ct), 0, ta.F - 2))
                fb = int(np.clip(np.searchsorted(tb.ticks, ct), 0, tb.F - 2))
                if np.max(np.abs(ta.chunks[fa, :4] - tb.chunks[fb, :4])) < 1e-2:
                    continue
                cf_all.append((ia, fa, ib, fb))
                if ta.end_success != tb.end_success:
                    cf_out.append((ia, fa, ib, fb) if ta.end_success > tb.end_success else (ib, fb, ia, fa))

    return trajs, cf_all, cf_out


def apply_mat_safe_3d_dr_(out: dict, keep_clean_future: bool = True):
    """In-place Mat-Safe Object-Aware 3D Semantic-Geometric Domain Randomization.

    CRITICAL FIX vs v5.1: NEVER recolors low-Z tabletop points (preserves `place_shoe` 1 cm target mat!),
    and excludes a 16 cm XY safety cylinder around the target mat `[0, -0.08]` from synthetic clutter!
    """
    pc0 = out['pc0']
    dg0 = out['dg0']
    dc0 = out['dc0']
    st0 = out['st0']
    B, T, N, _ = pc0.shape
    device = pc0.device

    # 1. Fine XYZ sensor noise + mild joint proprioception jitter on online view
    pc0[..., :3].add_(torch.randn_like(pc0[..., :3]) * 0.0025)
    st0[..., :14].add_(torch.randn_like(st0[..., :14]) * 0.004)
    # Mild jitter on valid DINO patch XYZ coordinates
    v0 = (dg0[..., 3:4] > 0.5).float()
    dg0[..., :3].add_(torch.randn_like(dg0[..., :3]) * 0.003 * v0)

    # 2. Consistent global table-height Z-shift (+/- 3.5 cm, matching demo_randomized.yml!)
    dz = torch.empty((B, 1, 1), device=device).uniform_(-0.035, 0.035)
    pc0[..., 2].add_(dz)
    dg0[..., 2].add_(dz * (dg0[..., 3] > 0.5).float())
    st0[..., 30].add_(dz.squeeze(-1))
    st0[..., 37].add_(dz.squeeze(-1))
    out['phys_cur'][:, 2].add_(dz.view(B))
    out['phys_cur'][:, 9].add_(dz.view(B))
    out['phys_fut'][..., 2].add_(dz.view(B, 1))
    out['phys_fut'][..., 9].add_(dz.view(B, 1))

    if keep_clean_future and 'pc_f' in out:
        for pf, dgf, sf in zip(out['pc_f'], out['dg_f'], out['st_f']):
            pf[..., 2].add_(dz)
            dgf[..., 2].add_(dz * (dgf[..., 3] > 0.5).float())
            sf[..., 30].add_(dz.squeeze(-1))
            sf[..., 37].add_(dz.squeeze(-1))

    # 3. Moderate photometric gain/bias on point cloud RGB ONLY (NO low-Z tabletop recoloring!)
    gain = torch.empty((B, 1, 1, 3), device=device).uniform_(0.78, 1.22)
    bias = torch.empty((B, 1, 1, 3), device=device).uniform_(-0.08, 0.08)
    pc0[..., 3:6].mul_(gain).add_(bias).clamp_(0.0, 1.0)

    # 4. Mat-safe synthetic clutter on head-camera points far from TCPs AND far from target mat [0, -0.08]
    do_clut = (torch.rand((B, 1, 1), device=device) < 0.50)
    ltcp = st0[:, :, 28:31].unsqueeze(2)
    rtcp = st0[:, :, 35:38].unsqueeze(2)
    xh = pc0[:, :, :N_PER_VIEW_V52, :3]
    mat_xy = torch.tensor([0.0, -0.08], device=device).view(1, 1, 1, 2)
    far_hands = ((xh - ltcp).norm(dim=-1) > 0.14) & ((xh - rtcp).norm(dim=-1) > 0.14)
    far_mat = ((xh[..., :2] - mat_xy).norm(dim=-1) > 0.16)
    cm = far_hands & far_mat & (torch.rand((B, T, N_PER_VIEW_V52), device=device) < 0.16) & do_clut
    if cm.any():
        cx = xh.clone()
        cx[..., 2] = cx[..., 2] + torch.empty_like(cx[..., 2]).uniform_(0.02, 0.08)
        cr = torch.rand((B, T, N_PER_VIEW_V52, 3), device=device)
        pc0[:, :, :N_PER_VIEW_V52, :3] = torch.where(cm.unsqueeze(-1), cx, xh)
        pc0[:, :, :N_PER_VIEW_V52, 3:6] = torch.where(cm.unsqueeze(-1), cr, pc0[:, :, :N_PER_VIEW_V52, 3:6])

    # 5. Online-only DINOv2 semantic feature jitter + random non-contact patch occlusion dropout (12%)
    dg0[..., 4:].add_(torch.randn_like(dg0[..., 4:]) * 0.045 * v0)
    dc0.add_(torch.randn_like(dc0) * 0.03)
    do_pdrop = (torch.rand((B, 1, 1), device=device) < 0.50)
    dxyz = dg0[..., :3]
    dfar = ((dxyz - ltcp).norm(dim=-1) > 0.14) & ((dxyz - rtcp).norm(dim=-1) > 0.14) & ((dxyz[..., :2] - mat_xy).norm(dim=-1) > 0.16)
    pdrop = dfar & (torch.rand((B, T, N_DINO_PATCHES), device=device) < 0.15) & do_pdrop
    if pdrop.any():
        dg0[..., 3:] = torch.where(pdrop.unsqueeze(-1), torch.zeros_like(dg0[..., 3:]), dg0[..., 3:])


class RoboTwinV52Dataset:
    def __init__(self, trajs, cf_all, cf_out, policy_tasks=('handover_block', 'place_shoe', 'stack_blocks_two')):
        self.trajs = trajs
        self.policy_by_task = {t: [] for t in policy_tasks}
        self.fail_by_task = {t: [] for t in policy_tasks}
        self.wm_all = []

        for idx, tr in enumerate(trajs):
            # Upweight randomized scenes (2x) so clean & randomized are strongly balanced!
            cond_reps = 2 if tr.cond == 'randomized' else 1
            for fi in range(tr.F - 1):
                for _ in range(cond_reps):
                    self.wm_all.append((idx, fi))
                if tr.task in policy_tasks:
                    if tr.end_success > 0.5:
                        if tr.is_recovery_aug:
                            if tr.ticks[fi] >= tr.rec_start_tick - 30:
                                for _ in range(2 * cond_reps):
                                    self.policy_by_task[tr.task].append((idx, fi))
                        else:
                            # Slightly upweight second half (placement/handover/release precision zone)
                            reps = cond_reps * (2 if tr.state[fi, 44] >= 0.35 else 1)
                            for _ in range(reps):
                                self.policy_by_task[tr.task].append((idx, fi))
                    else:
                        if (not tr.is_recovery_aug) or (tr.ticks[fi] >= tr.rec_start_tick - 30):
                            for _ in range(cond_reps):
                                self.fail_by_task[tr.task].append((idx, fi))

        self.policy_tasks = [t for t in policy_tasks if len(self.policy_by_task[t]) > 0]
        self.policy_by_task = {t: np.asarray(v, np.int32) for t, v in self.policy_by_task.items()}
        self.fail_by_task = {t: np.asarray(v, np.int32) for t, v in self.fail_by_task.items() if len(v) > 0}
        self.policy_all = np.concatenate([self.policy_by_task[t] for t in self.policy_tasks], axis=0)
        self.fail_all = np.concatenate(list(self.fail_by_task.values()), axis=0) if self.fail_by_task else np.zeros((0, 2), np.int32)
        self.wm_all = np.asarray(self.wm_all, np.int32)
        self.cf_all = np.asarray(cf_all, np.int32) if cf_all else np.zeros((0, 4), np.int32)
        self.cf_out = np.asarray(cf_out, np.int32) if cf_out else np.zeros((0, 4), np.int32)

    def _collate(self, items, device, rng=None, augment=False, keep_clean_future=True,
                 multi_stride=True, fixed_stride=None, include_futures=True):
        B = len(items)
        pc0 = np.empty((B, HIST_LEN_V52, N_POINTS_V52, 7), np.float32)
        dg0 = np.empty((B, HIST_LEN_V52, N_DINO_PATCHES, DINO_PATCH_DIM), np.float32)
        dc0 = np.empty((B, HIST_LEN_V52, 3, DINO_CLS_DIM), np.float32)
        st0 = np.empty((B, HIST_LEN_V52, STATE_DIM_V52), np.float32)
        act = np.empty((B, HORIZON_V52, 14), np.float32)
        phys_cur = np.empty((B, PHYS_DIM_V52), np.float32)
        phys_fut = np.empty((B, 4, PHYS_DIM_V52), np.float32)
        labels = np.empty((B, 6), np.float32)
        task_id = np.empty((B,), np.int64)
        dt_stride = np.empty((B,), np.float32)

        if include_futures:
            pc_fs = [np.empty((B, HIST_LEN_V52, N_POINTS_V52, 7), np.float32) for _ in range(4)]
            dg_fs = [np.empty((B, HIST_LEN_V52, N_DINO_PATCHES, DINO_PATCH_DIM), np.float32) for _ in range(4)]
            dc_fs = [np.empty((B, HIST_LEN_V52, 3, DINO_CLS_DIM), np.float32) for _ in range(4)]
            st_fs = [np.empty((B, HIST_LEN_V52, STATE_DIM_V52), np.float32) for _ in range(4)]

        horizons = (1, 2, 4, 6)  # +30, +60, +120, +180 ticks!
        for i, (idx, fi) in enumerate(items):
            tr = self.trajs[idx]
            if fixed_stride is not None:
                stride = int(fixed_stride)
            elif multi_stride and rng is not None:
                stride = 2 if (rng.random() < 0.40) else 1
            else:
                stride = 1
            dt_stride[i] = float(stride) * 0.5  # 0.5 for 30-tick (exec_wp=2), 1.0 for 60-tick (exec_wp=4)
            pc0[i], dg0[i], dc0[i], st0[i] = tr.window(fi, stride=stride)
            act[i] = tr.chunks[fi]
            phys_cur[i] = tr.phys[fi]
            f_idxs = [min(fi + h, tr.F - 1) for h in horizons]
            for hi, f_i in enumerate(f_idxs):
                phys_fut[i, hi] = tr.phys[f_i]
                if include_futures:
                    # Target EMA encoder always uses canonical stride=1 clean future geometry
                    pc_fs[hi][i], dg_fs[hi][i], dc_fs[hi][i], st_fs[hi][i] = tr.window(f_i, stride=1)
            labels[i] = (
                tr.end_success, tr.once_success,
                tr.progress[f_idxs[0]], tr.progress[f_idxs[1]], tr.progress[f_idxs[2]], tr.progress[f_idxs[3]],
            )
            task_id[i] = tr.task_id

        out = {
            'pc0': torch.from_numpy(pc0).to(device, non_blocking=True),
            'dg0': torch.from_numpy(dg0).to(device, non_blocking=True),
            'dc0': torch.from_numpy(dc0).to(device, non_blocking=True),
            'st0': torch.from_numpy(st0).to(device, non_blocking=True),
            'act': torch.from_numpy(act).to(device, non_blocking=True),
            'phys_cur': torch.from_numpy(phys_cur).to(device, non_blocking=True),
            'phys_fut': torch.from_numpy(phys_fut).to(device, non_blocking=True),
            'labels': torch.from_numpy(labels).to(device, non_blocking=True),
            'task_id': torch.from_numpy(task_id).to(device, non_blocking=True),
            'dt_stride': torch.from_numpy(dt_stride).to(device, non_blocking=True),
        }
        if include_futures:
            out['pc_f'] = [torch.from_numpy(x).to(device, non_blocking=True) for x in pc_fs]
            out['dg_f'] = [torch.from_numpy(x).to(device, non_blocking=True) for x in dg_fs]
            out['dc_f'] = [torch.from_numpy(x).to(device, non_blocking=True) for x in dc_fs]
            out['st_f'] = [torch.from_numpy(x).to(device, non_blocking=True) for x in st_fs]

        if augment:
            apply_mat_safe_3d_dr_(out, keep_clean_future=keep_clean_future)
        return out

    def sample_policy(self, batch_size, rng, device, augment=True, task_balanced=True,
                      include_futures=True, fixed_stride=None):
        if task_balanced and len(self.policy_tasks) > 1:
            items = []
            per_t = batch_size // len(self.policy_tasks)
            for ti, t in enumerate(self.policy_tasks):
                k = per_t if ti < len(self.policy_tasks) - 1 else (batch_size - len(items))
                pool = self.policy_by_task[t]
                items.extend(pool[rng.integers(0, len(pool), size=k)].tolist())
            return self._collate(items, device, rng=rng, augment=augment, keep_clean_future=augment,
                                 multi_stride=(fixed_stride is None), fixed_stride=fixed_stride,
                                 include_futures=include_futures)
        return self._collate(self.policy_all[rng.integers(0, len(self.policy_all), size=batch_size)],
                             device, rng=rng, augment=augment, keep_clean_future=augment,
                             multi_stride=(fixed_stride is None), fixed_stride=fixed_stride,
                             include_futures=include_futures)

    def sample_failures(self, batch_size, rng, device, augment=True):
        return self._collate(self.fail_all[rng.integers(0, len(self.fail_all), size=batch_size)],
                             device, rng=rng, augment=augment, keep_clean_future=False,
                             multi_stride=True, include_futures=False)

    def sample_wm(self, batch_size, rng, device, augment=True, keep_clean_future=True):
        return self._collate(self.wm_all[rng.integers(0, len(self.wm_all), size=batch_size)],
                             device, rng=rng, augment=augment, keep_clean_future=keep_clean_future,
                             multi_stride=True, include_futures=True)

    def sample_cf_pairs(self, batch_size, rng, device, outcome_only=False, augment=True):
        pool = self.cf_out if outcome_only else self.cf_all
        pairs = pool[rng.integers(0, len(pool), size=batch_size)]
        # Use identical stride across each counterfactual pair!
        s_fix = 2 if (augment and rng.random() < 0.35) else 1
        b1 = self._collate([(int(a), int(fa)) for a, fa, _, _ in pairs], device, rng=rng,
                           augment=augment, keep_clean_future=True, fixed_stride=s_fix, include_futures=True)
        b2 = self._collate([(int(b), int(fb)) for _, _, b, fb in pairs], device, rng=rng,
                           augment=False, keep_clean_future=False, fixed_stride=s_fix, include_futures=True)
        b2['pc0'] = b1['pc0'].clone()
        b2['dg0'] = b1['dg0'].clone()
        b2['dc0'] = b1['dc0'].clone()
        b2['st0'] = b1['st0'].clone()
        return b1, b2
