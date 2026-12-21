"""Unified Trainer for Counterfactual Decision JEPA-Flow (`CD-JEPA`) & Matched Baselines on RoboTwin 2.0 (4 Tasks).

Supports 5 fair modes on the exact same 4-task cleaned + hidden-physics dataset
(`handover_block`, `stack_blocks_two`, `place_shoe`, `stamp_seal`):
  - `cd_jepa`: Full PhysicalBeliefFilter + 4-Loss CD-JEPA World/Decision Model + Two-Phase CF-Bridge Flow
  - `direct` : Symmetric Direct-CD (explicit 24-D physics predictor + identical CF-Bridge Flow + clean trunk)
  - `aux`    : Matched Appearance-Invariant Stage-1 EMA-JEPA pretraining + standard Flow Matching
  - `action` : From-scratch Flow Matching policy (`CFBridgeDiT` without world model)
  - `dp3_mv_dino`: External SOTA baseline `DP3MultiViewDINOPolicyV52` retrained on the exact same 4-task data!
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
import copy
import json
import math
from pathlib import Path
import time
import h5py
import numpy as np
import torch
import torch.nn.functional as F

from cd_jepa import CDJEPARoboTwinPolicy
from dataset_rt import ARM_DELTA_SCALE, ARM_IDXS, GRIP_IDXS, RT_TASK_MAP
from dataset_rt_v52 import apply_mat_safe_3d_dr_
from oc_cjad_v5 import vicreg_loss
from oc_cjad_v52 import DP3MultiViewDINOPolicyV52
from rt_v52_common import (
    DINO_CLS_DIM,
    DINO_PATCH_DIM,
    HIST_LEN_V52,
    HORIZON_V52,
    N_DINO_PATCHES,
    N_POINTS_V52,
    PHYS_DIM_V52,
    STATE_DIM_V52,
)

POLICY_TASKS_4 = ('handover_block', 'stack_blocks_two', 'place_shoe', 'stamp_seal')
SLOW_BRANCHES = {'close8', 'close12', 'close', 'late', 'repeat', 'opposite_wrist', 'wrist'}
SABOTAGED_CF = {'cf_premature_drop', 'cf_late_grip_stuck', 'cf_fast_slip', 'open', 'premature_release'}
FAST_WIN_BRANCHES = {
    'expert', 'expert_hold', 'fast_handover_catchup', 'probe_adapt_win', 'cf_equiv_win',
    'rec_jitter', 'rec_reclose8', 'rec_reclose6', 'rec_reclose10', 'rec_rewind12', 'early',
}


@torch.no_grad()
def update_ema_weights(ema_model, src_model, decay: float = 0.995):
    for p_e, p_s in zip(ema_model.parameters(), src_model.parameters()):
        p_e.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)


class CDTrajectoryRT:
    __slots__ = (
        'traj_id', 'task', 'task_id', 'cond', 'seed', 'branch', 'regime', 'source_key', 'F',
        'pc', 'dino_grid', 'dino_cls', 'state', 'phys', 'chunks', 'ticks', 'done_flags',
        'phys_params', 'rec_start_tick', 'end_success', 'once_success', 'is_recovery_aug',
        'is_fast_win', 'is_corrupt_rand', 'progress', 'commit_targets',
    )

    def __init__(self, traj_id, task, cond, seed, branch, regime, source_key,
                 pc, dino_grid, dino_cls, state, phys, chunks, ticks, done_flags, phys_params,
                 rec_start_tick, end_success, once_success, is_recovery_aug):
        self.traj_id = str(traj_id)
        self.task = str(task)
        self.task_id = RT_TASK_MAP[task]
        self.cond = str(cond)
        self.seed = int(seed)
        self.branch = str(branch)
        self.regime = str(regime)
        self.source_key = str(source_key)
        self.F = int(pc.shape[0])
        self.pc = pc
        self.dino_grid = dino_grid
        self.dino_cls = dino_cls
        self.state = state
        self.phys = phys
        self.chunks = chunks
        self.ticks = ticks
        self.rec_start_tick = int(rec_start_tick)
        self.end_success = float(end_success)
        self.once_success = float(once_success)
        self.is_recovery_aug = bool(is_recovery_aug)
        self.done_flags = np.asarray(done_flags, dtype=np.float32) if done_flags is not None else np.zeros((self.F,), np.float32)
        self.phys_params = np.asarray(phys_params, dtype=np.float32) if phys_params is not None else np.array([1.0, 0.85], np.float32)

        self.is_corrupt_rand = (
            self.cond == 'randomized'
            and (self.branch == 'expert' or self.is_recovery_aug or self.branch.startswith('rec_'))
            and (self.branch not in SABOTAGED_CF)
            and (not self.branch.startswith('cf_'))
            and self.end_success < 0.5
            and self.once_success < 0.5
        )
        self.is_fast_win = (self.end_success > 0.5) and (self.branch in FAST_WIN_BRANCHES)

        d_obj = np.linalg.norm(phys[:, 14:17], axis=-1)
        d0 = float(d_obj[0]) if len(d_obj) > 0 else 0.0
        raw_prog = (d0 - d_obj) * 2.5 + phys[:, 23] * 0.8 + self.done_flags * 0.4
        if self.task == 'place_shoe' and len(phys) > 0:
            q_dot = np.abs(np.sum(phys[:, 3:7] * phys[:, 10:14], axis=-1))
            raw_prog = raw_prog + (q_dot - float(q_dot[0])) * 1.4
        sign_mult = 1.0 if end_success > 0.5 else 0.25
        self.progress = np.clip(raw_prog * sign_mult, -1.0, 2.5).astype(np.float32)

        # Non-Monotonic Chatter-Free Commitment Targets `y_commit (F, 4)` for k in {2, 3, 4} (indices 1, 2, 3)
        # Pre-grasp, bimanual handover, gripper switch, pre-placement, and low-mu slip favor k=2;
        # Free-space approach and terminal hold (`done_flags > 0.5`) favor k=4!
        y_c = np.zeros((self.F, 4), dtype=np.float32)
        low_mu_risk = float(self.phys_params[1]) < 0.45
        for fi in range(self.F):
            chk = self.chunks[fi]  # (16, 14)
            g0 = chk[0, GRIP_IDXS]
            d_l = float(np.linalg.norm(self.phys[fi, 17:20]))
            d_r = float(np.linalg.norm(self.phys[fi, 20:23]))
            d_targ = float(np.linalg.norm(self.phys[fi, 14:17]))
            near_contact = min(d_l, d_r) < 0.080
            near_handover = (d_l < 0.115) and (d_r < 0.115)
            near_place = d_targ < 0.085
            is_hold_done = self.done_flags[fi] > 0.5
            grip_switch = float(np.max(np.abs(chk[:4, GRIP_IDXS] - g0[None, :]))) > 0.20
            if self.end_success > 0.5:
                if (not is_hold_done) and (grip_switch or near_handover or near_place or (near_contact and (low_mu_risk or self.phys[fi, 23] < 0.035))):
                    y_c[fi] = (0.90, 0.96, 0.80, 0.56)
                else:
                    y_c[fi] = (0.78, 0.83, 0.92, 0.99)
            else:
                base_f = 0.28 if self.once_success > 0.5 else 0.14
                y_c[fi] = (base_f, base_f * 0.8, 0.06, 0.02)
        self.commit_targets = y_c

    def window(self, fi: int, stride_kf: float = 1.0):
        """Extract 4-frame history supporting fractional/integer keyframe strides (e.g. exec_wp in {1,2,3,4})."""
        s_int = max(int(round(stride_kf)), 1)
        offsets = np.arange(-(HIST_LEN_V52 - 1), 1) * s_int
        idx = np.clip(fi + offsets, 0, self.F - 1)
        pc_w = self.pc[idx]
        dg_w = self.dino_grid[idx]
        dc_w = self.dino_cls[idx]
        st_w = self.state[idx].copy()
        if abs(stride_kf - 1.0) > 1e-3:
            for k in range(HIST_LEN_V52):
                cur_i = int(idx[k])
                prev_i = max(cur_i - s_int, 0)
                dt_k = max(cur_i - prev_i, 1)
                q_cur = self.state[cur_i, :14]
                q_prv = self.state[prev_i, :14]
                st_w[k, 14:28] = np.clip((q_cur - q_prv) / (ARM_DELTA_SCALE * float(dt_k)), -2.0, 2.0)
        return pc_w, dg_w, dc_w, st_w


def _load_h5_cd(fp: Path, trajs: list, id_to_idx: dict, by_source: dict):
    if not fp.exists():
        return
    with h5py.File(fp, 'r') as hf:
        if not hf.attrs.get('complete', False):
            return
        for gk in sorted(hf.keys()):
            g = hf[gk]
            tid = str(g.attrs['traj_id'])
            if tid in id_to_idx:
                continue
            df = g['done_flags'][()] if 'done_flags' in g else None
            pp = g['phys_params'][()] if 'phys_params' in g else None
            reg = g.attrs.get('regime', 'native')
            # Normalize source_key across base + cd_triplets on the same (task, cond, seed) scene!
            raw_sk = str(g.attrs['source_key'])
            norm_sk = raw_sk.split('/cd_')[0]
            tr = CDTrajectoryRT(
                traj_id=tid, task=g.attrs['task'], cond=g.attrs['cond'],
                seed=g.attrs['seed'], branch=g.attrs['branch'], regime=reg, source_key=norm_sk,
                pc=g['pc'][()], dino_grid=g['dino_grid'][()], dino_cls=g['dino_cls'][()],
                state=g['state'][()], phys=g['phys'][()], chunks=g['chunks'][()], ticks=g['ticks'][()],
                done_flags=df, phys_params=pp,
                rec_start_tick=g.attrs['rec_start_tick'],
                end_success=bool(g.attrs['end_success']),
                once_success=bool(g.attrs['once_success']),
                is_recovery_aug=bool(g.attrs['is_recovery_aug']),
            )
            idx = len(trajs)
            trajs.append(tr)
            id_to_idx[tid] = idx
            by_source.setdefault(norm_sk, []).append(idx)


def load_rt_cd_split(base_dino_dir: Path, cd_dir: Path, split: str,
                     phase4_root: Path = None, handover_aug_h5: Path = None):
    trajs, id_to_idx, by_source = [], {}, {}
    for fp in sorted(base_dino_dir.glob(f'{split}_*.h5')):
        _load_h5_cd(fp, trajs, id_to_idx, by_source)
    if cd_dir is not None and cd_dir.exists():
        _load_h5_cd(cd_dir / f'{split}_stamp_seal.h5', trajs, id_to_idx, by_source)
        if split == 'fit':
            for fp in sorted(cd_dir.glob('fit_cd_triplets_*.h5')):
                _load_h5_cd(fp, trajs, id_to_idx, by_source)
    if split == 'fit' and handover_aug_h5 is not None and handover_aug_h5.exists():
        _load_h5_cd(handover_aug_h5, trajs, id_to_idx, by_source)

    cf_equiv, cf_bifurc = [], []
    # 1. Official phase4 counterfactual pairs
    if phase4_root is not None:
        cf_path = phase4_root / 'robot_phase4' / 'counterfactual_pairs.jsonl'
        if cf_path.exists():
            with cf_path.open(encoding='utf-8') as f:
                for line in f:
                    p = json.loads(line)
                    if p.get('platform') != 'RoboTwin' or p.get('split') != split or not p.get('usable'):
                        continue
                    ia, ib = id_to_idx.get(p['reference_id']), id_to_idx.get(p['alternative_id'])
                    if ia is None or ib is None:
                        continue
                    ta, tb = trajs[ia], trajs[ib]
                    if ta.is_corrupt_rand or tb.is_corrupt_rand:
                        continue
                    ct = int(p.get('camera_tick', p.get('decision_tick', 0)))
                    fa = int(np.clip(np.searchsorted(ta.ticks, ct), 0, ta.F - 2))
                    fb = int(np.clip(np.searchsorted(tb.ticks, ct), 0, tb.F - 2))
                    if ta.end_success > 0.5 and tb.end_success > 0.5:
                        cf_equiv.append((ia, fa, ib, fb))
                    elif ta.end_success != tb.end_success:
                        cf_bifurc.append((ia, fa, ib, fb) if ta.end_success > tb.end_success else (ib, fb, ia, fa))

    # 2. Same-scene multi-branch pairs (including hidden-physics decision triplets!)
    for _, idxs in by_source.items():
        if len(idxs) < 2:
            continue
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                ia, ib = idxs[i], idxs[j]
                ta, tb = trajs[ia], trajs[ib]
                if ta.cond != tb.cond or ta.is_corrupt_rand or tb.is_corrupt_rand:
                    continue
                ct = max(ta.rec_start_tick, tb.rec_start_tick)
                if ct <= 0:
                    ct = int(min(ta.ticks[-1], tb.ticks[-1]) * 0.55)
                fa = int(np.clip(np.searchsorted(ta.ticks, ct), 0, ta.F - 2))
                fb = int(np.clip(np.searchsorted(tb.ticks, ct), 0, tb.F - 2))
                diff_a = float(np.max(np.abs(ta.chunks[fa, :4] - tb.chunks[fb, :4])))
                if diff_a < 1.2e-2:
                    continue
                if ta.end_success > 0.5 and tb.end_success > 0.5:
                    cf_equiv.append((ia, fa, ib, fb))
                elif ta.end_success != tb.end_success:
                    w_pair = (ia, fa, ib, fb) if ta.end_success > tb.end_success else (ib, fb, ia, fa)
                    cf_bifurc.append(w_pair)
                    if trajs[w_pair[2]].branch in SABOTAGED_CF:
                        cf_bifurc.append(w_pair)
    return trajs, cf_equiv, cf_bifurc, by_source


class RoboTwinCDDataset:
    def __init__(self, trajs, cf_equiv, cf_bifurc, by_source, policy_tasks=POLICY_TASKS_4):
        self.trajs = trajs
        self.policy_by_task = {t: [] for t in policy_tasks}
        self.wm_all = []
        self.fail_by_source = {}
        self.equiv_by_source = {}
        self.n_corrupt_filtered = 0

        for sk, idxs in by_source.items():
            wins = [i for i in idxs if trajs[i].end_success > 0.5 and not trajs[i].is_corrupt_rand and trajs[i].branch not in SABOTAGED_CF]
            fails = [i for i in idxs if trajs[i].end_success < 0.5 and not trajs[i].is_corrupt_rand]
            if fails:
                self.fail_by_source[sk] = fails
            if len(wins) >= 2:
                self.equiv_by_source[sk] = wins

        for idx, tr in enumerate(trajs):
            if tr.is_corrupt_rand:
                self.n_corrupt_filtered += 1
                continue
            cond_reps = 2 if tr.cond == 'randomized' else 1
            is_sab = tr.branch in SABOTAGED_CF or (tr.branch.startswith('cf_') and tr.branch != 'cf_equiv_win')

            for fi in range(tr.F - 1):
                for _ in range(cond_reps):
                    self.wm_all.append((idx, fi))

                if tr.task not in policy_tasks or tr.end_success < 0.5 or is_sab:
                    continue

                if tr.task == 'handover_block':
                    q_g = tr.state[fi, GRIP_IDXS]
                    a_g01 = 0.5 * (tr.chunks[fi, :4][:, GRIP_IDXS] + 1.0)
                    is_grip = float(np.max(np.abs(a_g01 - q_g[None, :]))) > 0.18
                    is_hold = tr.done_flags[fi] > 0.5
                    if tr.branch in ('fast_handover_catchup', 'probe_adapt_win') or tr.is_recovery_aug:
                        if tr.ticks[fi] >= tr.rec_start_tick - 30:
                            for _ in range(2 * cond_reps):
                                self.policy_by_task[tr.task].append((idx, fi))
                    elif tr.branch == 'expert_hold':
                        reps = cond_reps * (2 if (is_hold or is_grip) else 1)
                        for _ in range(reps):
                            self.policy_by_task[tr.task].append((idx, fi))
                    elif tr.branch in SLOW_BRANCHES:
                        if (fi % 3 == 0) or is_grip:
                            self.policy_by_task[tr.task].append((idx, fi))
                    else:
                        reps = cond_reps * (2 if tr.state[fi, 44] >= 0.35 else 1)
                        for _ in range(reps):
                            self.policy_by_task[tr.task].append((idx, fi))
                else:
                    # Keep stack_blocks_two, place_shoe, stamp_seal sharp & undiluted (probe_adapt_win @ 1x post-fork)
                    if tr.branch == 'probe_adapt_win':
                        if tr.ticks[fi] >= tr.rec_start_tick - 30:
                            for _ in range(cond_reps):
                                self.policy_by_task[tr.task].append((idx, fi))
                    elif tr.branch == 'cf_equiv_win':
                        if fi % 2 == 0:
                            self.policy_by_task[tr.task].append((idx, fi))
                    elif tr.is_recovery_aug:
                        if tr.ticks[fi] >= tr.rec_start_tick - 30:
                            for _ in range(2 * cond_reps):
                                self.policy_by_task[tr.task].append((idx, fi))
                    else:
                        reps = cond_reps * (2 if tr.state[fi, 44] >= 0.35 else 1)
                        for _ in range(reps):
                            self.policy_by_task[tr.task].append((idx, fi))

        self.policy_tasks = [t for t in policy_tasks if len(self.policy_by_task[t]) > 0]
        self.policy_by_task = {t: np.asarray(v, np.int32) for t, v in self.policy_by_task.items() if len(v) > 0}
        self.wm_all = np.asarray(self.wm_all, np.int32)
        self.cf_equiv = np.asarray(cf_equiv, np.int32) if cf_equiv else np.zeros((0, 4), np.int32)
        self.cf_bifurc = np.asarray(cf_bifurc, np.int32) if cf_bifurc else np.zeros((0, 4), np.int32)

    def _synthesize_bad_action(self, act_win: np.ndarray, st_cur: np.ndarray, rng) -> np.ndarray:
        """Synthesize realistic contact/release/slip/alignment failure mode when no paired fail branch is at `fi`."""
        bad = act_win.copy()
        mode = int(rng.integers(0, 4))
        if mode == 0:
            # Premature gripper release + lateral slip drift
            bad[:10, GRIP_IDXS] = 0.95
            bad[:, ARM_IDXS] += rng.normal(0.0, 0.045, size=(1, len(ARM_IDXS))).astype(np.float32)
        elif mode == 1:
            # Stuck / late gripper transition + overshoot
            cur_g = st_cur[42:44] * 2.0 - 1.0
            bad[:, GRIP_IDXS] = cur_g[None, :]
            bad[:, ARM_IDXS] += rng.normal(0.0, 0.055, size=(1, len(ARM_IDXS))).astype(np.float32)
        elif mode == 2:
            # Slip-inducing excessive impulse / jerky arm velocity
            bad[:, ARM_IDXS] = np.clip(bad[:, ARM_IDXS] * 1.48 + rng.normal(0.0, 0.05, size=(1, len(ARM_IDXS))).astype(np.float32), -1.0, 1.0)
        else:
            # Coherent spatial placement/grasp offset (~6-14 cm error)
            offset = rng.uniform(-0.15, 0.15, size=(1, len(ARM_IDXS))).astype(np.float32)
            bad[:, ARM_IDXS] = np.clip(bad[:, ARM_IDXS] + offset, -1.0, 1.0)
        return np.clip(bad, -1.0, 1.0)

    def collate(self, items, device, rng=None, augment=False, keep_clean_copy=False,
                multi_stride=True, fixed_exec_wp=None, include_futures=True, include_cf_bridge=False):
        B = len(items)
        pc0 = np.empty((B, HIST_LEN_V52, N_POINTS_V52, 7), np.float32)
        dg0 = np.empty((B, HIST_LEN_V52, N_DINO_PATCHES, DINO_PATCH_DIM), np.float32)
        dc0 = np.empty((B, HIST_LEN_V52, 3, DINO_CLS_DIM), np.float32)
        st0 = np.empty((B, HIST_LEN_V52, STATE_DIM_V52), np.float32)
        act = np.empty((B, HORIZON_V52, 14), np.float32)
        act_bad = np.empty((B, HORIZON_V52, 14), np.float32) if include_cf_bridge else None
        act_equiv = np.empty((B, HORIZON_V52, 14), np.float32) if include_cf_bridge else None
        has_equiv = np.zeros((B,), np.float32) if include_cf_bridge else None
        phys_cur = np.empty((B, PHYS_DIM_V52), np.float32)
        phys_fut = np.empty((B, 4, PHYS_DIM_V52), np.float32)
        phys_params = np.empty((B, 2), np.float32)
        commit_y = np.empty((B, 4), np.float32)
        labels = np.empty((B, 3), np.float32)  # [end_succ, once_succ, mean_prog]
        fast_win = np.empty((B,), np.float32)
        task_id = np.empty((B,), np.int64)
        dt_stride = np.empty((B,), np.float32)

        if include_futures:
            pc_fs = [np.empty((B, HIST_LEN_V52, N_POINTS_V52, 7), np.float32) for _ in range(4)]
            dg_fs = [np.empty((B, HIST_LEN_V52, N_DINO_PATCHES, DINO_PATCH_DIM), np.float32) for _ in range(4)]
            dc_fs = [np.empty((B, HIST_LEN_V52, 3, DINO_CLS_DIM), np.float32) for _ in range(4)]
            st_fs = [np.empty((B, HIST_LEN_V52, STATE_DIM_V52), np.float32) for _ in range(4)]

        horizons = (1, 2, 4, 6)
        exec_menu = (2, 2, 2, 3, 4, 4)  # Chatter-free menu k in {2, 3, 4}!
        for i, (idx, fi) in enumerate(items):
            tr = self.trajs[idx]
            if fixed_exec_wp is not None:
                ewp = int(fixed_exec_wp)
            elif multi_stride and rng is not None:
                ewp = int(exec_menu[rng.integers(0, len(exec_menu))])
            else:
                ewp = 2
            stride_kf = 0.5 * float(ewp)
            dt_stride[i] = 0.25 * float(ewp)  # ewp=2 -> 0.50, ewp=4 -> 1.00, ewp=3 -> 0.75, ewp=1 -> 0.25
            pc0[i], dg0[i], dc0[i], st0[i] = tr.window(fi, stride_kf=stride_kf)
            act[i] = tr.chunks[fi]
            phys_cur[i] = tr.phys[fi]
            phys_params[i] = tr.phys_params
            commit_y[i] = tr.commit_targets[fi]
            f_idxs = [min(fi + h, tr.F - 1) for h in horizons]
            for hi, f_i in enumerate(f_idxs):
                phys_fut[i, hi] = tr.phys[f_i]
                if include_futures:
                    pc_fs[hi][i], dg_fs[hi][i], dc_fs[hi][i], st_fs[hi][i] = tr.window(f_i, stride_kf=1.0)
            labels[i] = (tr.end_success, tr.once_success, float(np.mean([tr.progress[x] for x in f_idxs])))
            fast_win[i] = 1.0 if tr.is_fast_win else 0.0
            task_id[i] = tr.task_id

            if include_cf_bridge and rng is not None:
                # 1. Paired real failing counterfactual from same scene if available, else physical failure mode
                f_cands = self.fail_by_source.get(tr.source_key)
                if f_cands and rng.random() < 0.55:
                    f_tr = self.trajs[int(f_cands[rng.integers(0, len(f_cands))])]
                    f_fi = int(np.clip(np.searchsorted(f_tr.ticks, tr.ticks[fi]), 0, f_tr.F - 1))
                    cand_b = f_tr.chunks[f_fi]
                    if np.max(np.abs(cand_b[:4] - act[i, :4])) > 0.02:
                        act_bad[i] = cand_b
                    else:
                        act_bad[i] = self._synthesize_bad_action(act[i], st0[i, -1], rng)
                else:
                    act_bad[i] = self._synthesize_bad_action(act[i], st0[i, -1], rng)

                # 2. Paired outcome-equivalent winner from same scene if available
                e_cands = [x for x in self.equiv_by_source.get(tr.source_key, ()) if x != idx]
                if e_cands:
                    e_tr = self.trajs[int(e_cands[rng.integers(0, len(e_cands))])]
                    e_fi = int(np.clip(np.searchsorted(e_tr.ticks, tr.ticks[fi]), 0, e_tr.F - 1))
                    act_equiv[i] = e_tr.chunks[e_fi]
                    has_equiv[i] = 1.0
                else:
                    act_equiv[i] = act[i]

        out = {
            'pc0': torch.from_numpy(pc0).to(device, non_blocking=True),
            'dg0': torch.from_numpy(dg0).to(device, non_blocking=True),
            'dc0': torch.from_numpy(dc0).to(device, non_blocking=True),
            'st0': torch.from_numpy(st0).to(device, non_blocking=True),
            'act': torch.from_numpy(act).to(device, non_blocking=True),
            'phys_cur': torch.from_numpy(phys_cur).to(device, non_blocking=True),
            'phys_fut': torch.from_numpy(phys_fut).to(device, non_blocking=True),
            'phys_params': torch.from_numpy(phys_params).to(device, non_blocking=True),
            'commit_y': torch.from_numpy(commit_y).to(device, non_blocking=True),
            'labels': torch.from_numpy(labels).to(device, non_blocking=True),
            'fast_win': torch.from_numpy(fast_win).to(device, non_blocking=True),
            'task_id': torch.from_numpy(task_id).to(device, non_blocking=True),
            'dt_stride': torch.from_numpy(dt_stride).to(device, non_blocking=True),
        }
        if keep_clean_copy:
            out['pc0_clean'] = out['pc0'].clone()
            out['dg0_clean'] = out['dg0'].clone()
            out['dc0_clean'] = out['dc0'].clone()
            out['st0_clean'] = out['st0'].clone()
        if include_futures:
            out['pc_f'] = [torch.from_numpy(x).to(device, non_blocking=True) for x in pc_fs]
            out['dg_f'] = [torch.from_numpy(x).to(device, non_blocking=True) for x in dg_fs]
            out['dc_f'] = [torch.from_numpy(x).to(device, non_blocking=True) for x in dc_fs]
            out['st_f'] = [torch.from_numpy(x).to(device, non_blocking=True) for x in st_fs]
        if include_cf_bridge:
            out['act_bad'] = torch.from_numpy(act_bad).to(device, non_blocking=True)
            out['act_equiv'] = torch.from_numpy(act_equiv).to(device, non_blocking=True)
            out['has_equiv'] = torch.from_numpy(has_equiv).to(device, non_blocking=True)
        if augment:
            apply_mat_safe_3d_dr_(out, keep_clean_future=True)
            # Stronger Appearance/Clutter Perturbation on non-contact background DINO patches (cures `randomized`!)
            _apply_clutter_dino_aug_(out)
        return out

    def sample_wm(self, batch_size, rng, device):
        items = self.wm_all[rng.integers(0, len(self.wm_all), size=batch_size)]
        return self.collate(items, device, rng=rng, augment=True, keep_clean_copy=True,
                            multi_stride=True, include_futures=True)

    def sample_pairs(self, pool, batch_size, rng, device):
        pairs = pool[rng.integers(0, len(pool), size=batch_size)]
        ewp = 4 if (rng.random() < 0.35) else 2
        b1 = self.collate([(int(a), int(fa)) for a, fa, _, _ in pairs], device, rng=rng,
                          augment=True, fixed_exec_wp=ewp, include_futures=True)
        b2 = self.collate([(int(b), int(fb)) for _, _, b, fb in pairs], device, rng=rng,
                          augment=False, fixed_exec_wp=ewp, include_futures=True)
        b2['pc0'] = b1['pc0'].clone(); b2['dg0'] = b1['dg0'].clone()
        b2['dc0'] = b1['dc0'].clone(); b2['st0'] = b1['st0'].clone()
        return b1, b2


def _apply_clutter_dino_aug_(b: dict):
    """Perturb background DINO patch features & RGB outside the 14 cm gripper contact zone!
    Forces `slot_enc` & `CD-JEPA` to become invariant to `randomized` table textures & distractor clutter!
    """
    dg = b['dg0']     # (B, L, 240, 68)
    dc = b['dc0']     # (B, L, 3, 384)
    st = b['st0']     # (B, L, 46)
    dev = dg.device
    B = dg.shape[0]
    if torch.rand(1, device=dev).item() < 0.65:
        xyz = dg[..., :3]
        ltcp = st[..., 28:31].unsqueeze(2)
        rtcp = st[..., 35:38].unsqueeze(2)
        far_l = (xyz - ltcp).pow(2).sum(-1, keepdim=True) > (0.14 ** 2)
        far_r = (xyz - rtcp).pow(2).sum(-1, keepdim=True) > (0.14 ** 2)
        bg_mask = (far_l & far_r).to(dg.dtype)
        # Jitter & randomly mask 25% of background clutter DINO patches
        drop_bg = (torch.rand((B, 1, dg.shape[2], 1), device=dev) < 0.25).to(dg.dtype) * bg_mask
        dg[..., 4:] = dg[..., 4:] * (1.0 - drop_bg) + bg_mask * torch.randn_like(dg[..., 4:]) * 0.35
        dc.add_(torch.randn_like(dc) * 0.20)


def _weighted_action_loss(pred: torch.Tensor, targ: torch.Tensor,
                          act_gt: torch.Tensor = None, st0: torch.Tensor = None) -> torch.Tensor:
    H = pred.shape[1]
    w_h = torch.linspace(1.6, 0.5, H, device=pred.device, dtype=pred.dtype).view(1, H, 1)
    w = w_h.expand_as(pred).clone()
    if act_gt is not None and st0 is not None:
        q_g = st0[:, -1, [42, 43]]
        a_g01 = 0.5 * (act_gt[:, :, [6, 13]] + 1.0)
        trans = ((a_g01 - q_g.unsqueeze(1)).abs() > 0.18).to(pred.dtype)
        w[:, :, 6] = w[:, :, 6] * (1.0 + 0.35 * trans[:, :, 0])
        w[:, :, 13] = w[:, :, 13] * (1.0 + 0.35 * trans[:, :, 1])
    return ((pred - targ).pow(2) * w).mean()


def _apply_stage2_drift_aug_(b: dict):
    st0 = b['st0']
    B, T, _ = st0.shape
    dev = st0.device
    st0[..., :14].add_(torch.randn((B, 1, 14), device=dev) * 0.008 + torch.randn((B, T, 14), device=dev) * 0.004)
    st0[..., 14:28].add_(torch.randn((B, T, 14), device=dev) * 0.04)
    st0[..., 28:31].add_(torch.randn((B, 1, 3), device=dev) * 0.003)
    st0[..., 35:38].add_(torch.randn((B, 1, 3), device=dev) * 0.003)


def sample_policy_cd(ds: RoboTwinCDDataset, batch_size: int, rng, device,
                     augment=True, fixed_exec_wp=None, include_cf_bridge=False):
    # Balanced 4-task allocation: 30% H / 32% S / 24% P / 14% stamp_seal
    weights = {'handover_block': 0.30, 'stack_blocks_two': 0.32, 'place_shoe': 0.24, 'stamp_seal': 0.14}
    avail = [t for t in POLICY_TASKS_4 if t in ds.policy_by_task]
    w_sum = sum(weights[t] for t in avail)
    items = []
    rem = batch_size
    for idx_t, t in enumerate(avail):
        k = rem if idx_t == len(avail) - 1 else int(round(batch_size * weights[t] / w_sum))
        rem -= k
        pool = ds.policy_by_task[t]
        items.extend(pool[rng.integers(0, len(pool), size=max(k, 1))].tolist())
    items = items[:batch_size]
    b = ds.collate(items, device, rng=rng, augment=augment, multi_stride=(fixed_exec_wp is None),
                   fixed_exec_wp=fixed_exec_wp, include_futures=False, include_cf_bridge=include_cf_bridge)
    if augment:
        _apply_stage2_drift_aug_(b)
    return b


def stage1_cd_step(model: CDJEPARoboTwinPolicy, ds: RoboTwinCDDataset, rng, device, batch_size, mode):
    """4 Parsimonious, Mathematically Grounded Stage-1 Objectives (Zero 13-Loss Soup!)."""
    b = ds.sample_wm(batch_size, rng, device)
    z_wm = model.encoder.slot_enc(b['pc0'], b['dg0'], b['dc0'], b['st0'], b['task_id'], b['dt_stride'], drop_wrist_prob=0.0)
    mu_psi, sigma_psi, prec_t, carry_0 = model.belief_filter(b['pc0'], b['st0'])
    f_jepa, f_phys, u_dec = model.world.predict(z_wm, mu_psi, sigma_psi, b['act'], b['task_id'], b['dt_stride'])
    p_cur = model.norm_phys(b['phys_cur'])
    p_fut = model.norm_phys(b['phys_fut'])

    if mode == 'aux':
        # Matched Appearance-Invariant EMA-JEPA Pretraining for Future-Aux!
        f_targ = model.encode_target_horizons(b['pc_f'], b['dg_f'], b['dc_f'], b['st_f'], b['task_id'])
        with torch.no_grad():
            z_clean = model.target_encoder(b['pc0_clean'], b['dg0_clean'], b['dc0_clean'], b['st0_clean'],
                                           b['task_id'], b['dt_stride'], drop_wrist_prob=0.0)
        l_inv = (1.0 - F.cosine_similarity(z_wm, z_clean, dim=-1)).mean()
        l_pred = F.smooth_l1_loss(f_jepa, f_targ) + 0.5 * F.smooth_l1_loss(f_phys, p_fut) + \
                 0.5 * F.smooth_l1_loss(model.cur_phys_head(z_wm.mean(1)), p_cur)
        total = l_pred + 0.35 * l_inv + 0.05 * vicreg_loss(z_wm)
        return total, dict(jepa=round(l_pred.item(), 4), inv=round(l_inv.item(), 4))

    # Objective 1: 2-Step Belief-Conditioned AISA-JEPA (or Direct Physics) + Physics Belief Grounding
    l_phys_bel0 = model.belief_filter.physics_grounding_loss(mu_psi, sigma_psi, b['phys_params'])
    if mode == 'cd_jepa':
        f_targ = model.encode_target_horizons(b['pc_f'], b['dg_f'], b['dc_f'], b['st_f'], b['task_id'])
        with torch.no_grad():
            z_clean = model.target_encoder(b['pc0_clean'], b['dg0_clean'], b['dc0_clean'], b['st0_clean'],
                                           b['task_id'], b['dt_stride'], drop_wrist_prob=0.0)
        l_inv = (1.0 - F.cosine_similarity(z_wm, z_clean, dim=-1)).mean()
        S = model.num_slots
        mu_1, sig_1, _, _ = model.belief_filter(
            b['pc_f'][0], b['st_f'][0], belief_carry=carry_0,
            f_cur=f_targ[:, :S].detach(), f_pred_prev=f_jepa[:, :S].detach(),
        )
        l_phys_bel = 0.5 * (l_phys_bel0 + model.belief_filter.physics_grounding_loss(mu_1, sig_1, b['phys_params']))
        u_targ = model.world.extract_u_dec(f_targ, mu_psi.detach(), sigma_psi.detach(), b['task_id']).detach()
        u_post = model.world.extract_u_dec(f_jepa.detach(), mu_1, sig_1, b['task_id'])
        cur_r = model.current_fut_repr(z_wm)
        l_dyn = (1.5 * F.smooth_l1_loss(f_jepa, f_targ)
                 + 0.7 * F.smooth_l1_loss(u_dec, u_targ)
                 + 0.35 * F.smooth_l1_loss(u_post, u_targ)
                 + 0.6 * F.smooth_l1_loss(f_phys, p_fut)
                 + 0.5 * F.smooth_l1_loss(model.cur_phys_head(z_wm.mean(1)), p_cur)
                 + 0.35 * l_inv + 0.30 * l_phys_bel + 0.05 * vicreg_loss(z_wm))
        realized, targ_r = f_jepa, f_targ
    else:  # mode == 'direct'
        cur_r = model.current_fut_repr(z_wm)
        mu_1, sig_1, _, _ = model.belief_filter(b['pc_f'][0], b['st_f'][0], belief_carry=carry_0)
        l_phys_bel = 0.5 * (l_phys_bel0 + model.belief_filter.physics_grounding_loss(mu_1, sig_1, b['phys_params']))
        u_targ = model.world.extract_u_dec(p_fut, mu_psi.detach(), sigma_psi.detach(), b['task_id']).detach()
        u_post = model.world.extract_u_dec(f_phys.detach(), mu_1, sig_1, b['task_id'])
        l_dyn = (1.8 * F.smooth_l1_loss(f_phys, p_fut)
                 + 0.7 * F.smooth_l1_loss(u_dec, u_targ)
                 + 0.35 * F.smooth_l1_loss(u_post, u_targ)
                 + 0.6 * F.smooth_l1_loss(cur_r.squeeze(1), p_cur)
                 + 0.30 * l_phys_bel)
        realized, targ_r = f_phys, p_fut

    # Objective 2: Counterfactual Decision Equivalence (y1==y2) vs Bifurcation (yw > yl) + Anchor `u*`
    l_dec = torch.tensor(0.0, device=device)
    win_m = b['fast_win'] > 0.5
    if not win_m.any():
        win_m = b['labels'][:, 0] > 0.5
    if win_m.any():
        u_star, v_logit = model.world.optimal_anchor(
            z_wm.detach(), mu_psi.detach(), sigma_psi.detach(), b['task_id'], b['dt_stride']
        )
        l_dec = l_dec + F.smooth_l1_loss(u_star[win_m], u_targ[win_m]) + \
                0.5 * F.binary_cross_entropy_with_logits(v_logit, b['labels'][:, 0])

    cf_bs = max(batch_size // 2, 16)
    if len(ds.cf_equiv) >= 8:
        e1, e2 = ds.sample_pairs(ds.cf_equiv, cf_bs // 2, rng, device)
        ze = model.encoder.slot_enc(e1['pc0'], e1['dg0'], e1['dc0'], e1['st0'], e1['task_id'], e1['dt_stride'])
        me, se, _, _ = model.belief_filter(e1['pc0'], e1['st0'])
        _, _, ue1 = model.world.predict(ze, me, se, e1['act'], e1['task_id'], e1['dt_stride'])
        _, _, ue2 = model.world.predict(ze, me, se, e2['act'], e2['task_id'], e2['dt_stride'])
        # Outcome-Equivalent Invariance: pull equally successful distinct trajectories TOGETHER!
        l_dec = l_dec + 0.8 * F.smooth_l1_loss(ue1, ue2)

    l_rank = torch.tensor(0.0, device=device)
    if len(ds.cf_bifurc) >= 8:
        w1, l2 = ds.sample_pairs(ds.cf_bifurc, cf_bs, rng, device)
        zw = model.encoder.slot_enc(w1['pc0'], w1['dg0'], w1['dc0'], w1['st0'], w1['task_id'], w1['dt_stride'])
        mw, sw_b, _, _ = model.belief_filter(w1['pc0'], w1['st0'])
        cur_w = model.current_fut_repr(zw).detach()
        fw, pw, uw = model.world.predict(zw, mw, sw_b, w1['act'], w1['task_id'], w1['dt_stride'])
        fl, pl, ul = model.world.predict(zw, mw, sw_b, l2['act'], l2['task_id'], l2['dt_stride'])
        if mode == 'cd_jepa':
            tw = model.encode_target_horizons(w1['pc_f'], w1['dg_f'], w1['dc_f'], w1['st_f'], w1['task_id'])
            tl = model.encode_target_horizons(l2['pc_f'], l2['dg_f'], l2['dc_f'], l2['st_f'], l2['task_id'])
            l_dec = l_dec + F.smooth_l1_loss(fw - fl, tw - tl)
            rw_r, rl_r = fw, fl
        else:
            l_dec = l_dec + F.smooth_l1_loss(pw - pl, model.norm_phys(w1['phys_fut']) - model.norm_phys(l2['phys_fut']))
            rw_r, rl_r = pw, pl

        # Maximize decision separation between outcome-flipping branches & pull u* toward uw away from ul
        u_dist = (uw - ul).norm(dim=-1).mean(dim=-1)
        u_st_cf, _ = model.world.optimal_anchor(zw.detach(), mw.detach(), sw_b.detach(), w1['task_id'], w1['dt_stride'])
        d_pos = (1.0 - F.cosine_similarity(u_st_cf, uw.detach(), dim=-1)).mean(dim=-1)
        d_neg = (1.0 - F.cosine_similarity(u_st_cf, ul.detach(), dim=-1)).mean(dim=-1)
        l_dec = l_dec + 0.7 * F.relu(1.10 - u_dist).mean() + 0.6 * F.relu(0.22 + d_pos - d_neg).mean()

        qw, _ = model.world.evaluate_q_and_info(zw.detach(), mw.detach(), sw_b.detach(), rw_r, cur_w, uw)
        ql, _ = model.world.evaluate_q_and_info(zw.detach(), mw.detach(), sw_b.detach(), rl_r, cur_w, ul)
        l_rank = F.softplus(1.0 - 3.2 * (qw[..., :4].mean(dim=(1, 2)) - ql[..., :4].mean(dim=(1, 2)))).mean()

    # Objective 3 & 4: Horizon Commitment Value `Q_commit(2..4)` & Epistemic Precision Gain `delta_prec`
    q_pred, dprec_hat = model.world.evaluate_q_and_info(
        z_wm.detach(), mu_psi.detach(), sigma_psi.detach(), realized.detach(), cur_r.detach(), u_dec.detach()
    )
    q_real, _ = model.world.evaluate_q_and_info(
        z_wm.detach(), mu_psi.detach(), sigma_psi.detach(), targ_r.detach(), cur_r.detach(), u_targ.detach()
    )
    yc_exp = b['commit_y'].unsqueeze(1).expand(-1, q_pred.shape[1], -1)
    yo_exp = b['labels'][:, 1:2].unsqueeze(1).expand(-1, q_pred.shape[1], -1)
    yp_exp = b['labels'][:, 2:3].unsqueeze(1).expand(-1, q_pred.shape[1], -1)
    l_q_p = F.binary_cross_entropy_with_logits(q_pred[..., :4], yc_exp) + \
            0.3 * F.binary_cross_entropy_with_logits(q_pred[..., 4:5], yo_exp) + \
            0.3 * F.smooth_l1_loss(q_pred[..., 5:6], yp_exp)
    l_q_r = F.binary_cross_entropy_with_logits(q_real[..., :4], yc_exp)
    l_commit = 0.65 * l_q_p + 0.35 * l_q_r + 1.0 * l_rank

    with torch.no_grad():
        fut_dprecs = []
        for hi in range(4):
            _, _, pf_h, _ = model.belief_filter(b['pc_f'][hi], b['st_f'][hi])
            fut_dprecs.append((pf_h - prec_t).clamp(min=0.0, max=4.0))
        targ_dprec = torch.stack(fut_dprecs, dim=1)  # (B, 4, belief_dim)
    l_info = F.smooth_l1_loss(dprec_hat, targ_dprec)

    total = l_dyn + 1.1 * l_dec + 1.0 * l_commit + 0.6 * l_info
    return total, dict(dyn=round(l_dyn.item(), 4), dec=round(l_dec.item(), 4),
                       com=round(l_commit.item(), 4), inf=round(l_info.item(), 4))


@torch.no_grad()
def eval_cd_world(model: CDJEPARoboTwinPolicy, val_ds: RoboTwinCDDataset, device, mode):
    if mode not in ('cd_jepa', 'direct') or len(val_ds.cf_bifurc) == 0:
        return {}
    model.eval()
    rng = np.random.default_rng(777)
    enc = model.wm_encoder if model.wm_frozen else model.encoder.slot_enc
    br_ok, rk_ok, ph_errs, sep_gaps = [], [], [], []
    for _ in range(6):
        w1, l2 = val_ds.sample_pairs(val_ds.cf_bifurc, 32, rng, device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            z = enc(w1['pc0'], w1['dg0'], w1['dc0'], w1['st0'], w1['task_id'], w1['dt_stride'])
            mw, sw, pt, _ = model.belief_filter(w1['pc0'], w1['st0'])
            cur_r = model.current_fut_repr(z)
            fw, pw, uw = model.world.predict(z, mw, sw, w1['act'], w1['task_id'], w1['dt_stride'])
            fl, pl, ul = model.world.predict(z, mw, sw, l2['act'], l2['task_id'], l2['dt_stride'])
            ph_errs.append(F.smooth_l1_loss(pw.float(), model.norm_phys(w1['phys_fut'])).item())
            if mode == 'cd_jepa':
                t1 = model.encode_target_horizons(w1['pc_f'], w1['dg_f'], w1['dc_f'], w1['st_f'], w1['task_id'])
                t2 = model.encode_target_horizons(l2['pc_f'], l2['dg_f'], l2['dc_f'], l2['st_f'], l2['task_id'])
                p1, p2 = fw, fl
            else:
                t1, t2 = model.norm_phys(w1['phys_fut']), model.norm_phys(l2['phys_fut'])
                p1, p2 = pw, pl
            d11 = (p1 - t1).pow(2).mean(dim=(1, 2)); d12 = (p1 - t2).pow(2).mean(dim=(1, 2))
            d22 = (p2 - t2).pow(2).mean(dim=(1, 2)); d21 = (p2 - t1).pow(2).mean(dim=(1, 2))
            br_ok.append(((d11 < d12).float().mean().item() + (d22 < d21).float().mean().item()) * 0.5)

            qw, _ = model.world.evaluate_q_and_info(z, mw, sw, p1, cur_r, uw)
            ql, _ = model.world.evaluate_q_and_info(z, mw, sw, p2, cur_r, ul)
            rk_ok.append((qw[..., :4].mean(dim=(1, 2)) > ql[..., :4].mean(dim=(1, 2))).float().mean().item())

            # Measure decision residual norm gap: ||r_dec(a_lose)|| - ||r_dec(a_win)|| (must be > 0!)
            u_star, _ = model.world.optimal_anchor(z, mw, sw, w1['task_id'], w1['dt_stride'])
            rn_w = (u_star - uw).float().norm(dim=-1).mean(dim=-1)
            rn_l = (u_star - ul).float().norm(dim=-1).mean(dim=-1)
            sep_gaps.append((rn_l - rn_w).mean().item())

    model.train()
    return {
        'val_cf_branch_acc': round(float(np.mean(br_ok)), 4),
        'val_cf_rank_acc': round(float(np.mean(rk_ok)), 4),
        'val_phys_err': round(float(np.mean(ph_errs)), 4),
        'val_r_dec_gap': round(float(np.mean(sep_gaps)), 4),
    }


def stage2_cd_step(model, ds: RoboTwinCDDataset, rng, device, batch_size, mode,
                   step: int = 0, mask_prob: float = 0.20):
    """Decoupled Full-Interval Pure Base Flow + Tangent-Manifold Counterfactual Projector (`CD-JEPA v2`)!"""
    need_bridge = mode in ('cd_jepa', 'direct')
    b = sample_policy_cd(ds, batch_size, rng, device, augment=True, include_cf_bridge=need_bridge)
    B = b['act'].shape[0]
    act_win = b['act']
    eps = torch.randn_like(act_win)

    if mode == 'dp3_mv_dino':
        tau = torch.rand(B, device=device)
        x_act = (1.0 - tau[:, None, None]) * act_win + tau[:, None, None] * eps
        obs_c = model.encode_obs(b['pc0'], b['dg0'], b['dc0'], b['st0'], b['task_id'], b['dt_stride'])
        v_pred = model.forward_vel(x_act, tau, obs_c)
        loss = _weighted_action_loss(v_pred, act_win - eps, act_win, b['st0'])
        return loss, dict(v_act=round(loss.item(), 4), mp=0.0)

    z_slots, z_prec = model.encoder(b['pc0'], b['dg0'], b['dc0'], b['st0'], b['task_id'], b['dt_stride'],
                                    drop_wrist_prob=0.0, drop_prec_prob=0.0)
    z_pol = torch.cat([z_slots, z_prec], dim=1)

    if mode in ('action', 'aux'):
        tau = torch.rand(B, device=device)
        x_act = (1.0 - tau[:, None, None]) * act_win + tau[:, None, None] * eps
        v_pred = model.dit(x_act, tau, z_pol, b['dt_stride'])
        loss = _weighted_action_loss(v_pred, act_win - eps, act_win, b['st0'])
        return loss, dict(v_act=round(loss.item(), 4), mp=0.0)

    # --- `cd_jepa` & symmetric `direct`: Pure Full-Interval Base Flow + Orthogonal Manifold Projector! ---
    model.wm_encoder.eval(); model.world.eval(); model.belief_filter.eval()
    with torch.no_grad():
        z_wm = model.wm_encoder(b['pc0'], b['dg0'], b['dc0'], b['st0'], b['task_id'], b['dt_stride'])
        mu_psi, sigma_psi, prec_t, _ = model.belief_filter(b['pc0'], b['st0'])
        cur_r = model.current_fut_repr(z_wm)

    # 1. Pure Full-Interval Base Flow across 100% of tau in [0, 1] (ZERO phase-split corruption!)
    tau = torch.rand(B, device=device)
    x_base = (1.0 - tau[:, None, None]) * act_win + tau[:, None, None] * eps
    act_m = (torch.rand(B, device=device) >= mask_prob).to(x_base.dtype)
    v_base = model.dit(x_base, tau, z_pol, b['dt_stride'], mu_psi=mu_psi, sigma_psi=sigma_psi, active_mask=act_m)
    loss_base = _weighted_action_loss(v_base, act_win - eps, act_win, b['st0'])

    # 2. Tangent-Manifold Counterfactual Projector (`z_pol` & base `dit` strictly detached!)
    n_cf = max(B // 2, 16)
    tau_cf = 0.16 + 0.64 * torch.rand(n_cf, device=device)
    a_bad = b['act_bad'][:n_cf]
    eps_cf = eps[:n_cf]
    x_cf = (1.0 - tau_cf[:, None, None]) * a_bad + tau_cf[:, None, None] * eps_cf

    with torch.no_grad():
        zp_d = z_pol[:n_cf].detach()
        vb_cf = model.dit(x_cf, tau_cf, zp_d, b['dt_stride'][:n_cf], mu_psi=mu_psi[:n_cf], sigma_psi=sigma_psi[:n_cf])
    g_diag = model.world.compute_counterfactual_guidance(
        z_wm[:n_cf], mu_psi[:n_cf], sigma_psi[:n_cf], prec_t[:n_cf], cur_r[:n_cf],
        x_cf, vb_cf, tau_cf, b['task_id'][:n_cf], b['dt_stride'][:n_cf],
    )
    diff_w = act_win[:n_cf] - g_diag['a0'].to(act_win.dtype)
    d_star = diff_w / diff_w.norm(dim=(1, 2), keepdim=True).clamp(min=1e-4)

    d_cd, log_w = model.dit.project_counterfactual_dir(
        x_cf, g_diag['a0'].to(x_cf.dtype), g_diag['d_pot'].to(x_cf.dtype),
        tau_cf, zp_d, b['dt_stride'][:n_cf], mu_psi[:n_cf], sigma_psi[:n_cf],
        g_diag['fb_raw'].to(x_cf.dtype),
    )
    cos_align = (d_cd * d_star).sum(dim=(1, 2)).mean()
    loss_mp = (1.0 - cos_align) + 0.35 * F.smooth_l1_loss(d_cd, d_star) + 0.03 * log_w.pow(2).mean()

    return loss_base + 0.35 * loss_mp, dict(v_act=round(loss_base.item(), 4), mp=round(loss_mp.item(), 4))


def eval_cd_offline(model, val_ds: RoboTwinCDDataset, device, mode):
    model.eval()
    rng = np.random.default_rng(12345)
    wp4_s1, wp4_drift, wp4_msk, cos_raw, cos_proj = [], [], [], [], []
    drift_gen = torch.Generator(device=device).manual_seed(202612)

    for _ in range(8):
        b = sample_policy_cd(val_ds, 32, rng, device, augment=False, fixed_exec_wp=2,
                             include_cf_bridge=(mode in ('cd_jepa', 'direct')))
        gen = torch.Generator(device=device).manual_seed(999)
        obs = (b['pc0'], b['dg0'], b['dc0'], b['st0'])
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            if mode == 'dp3_mv_dino':
                pa, _ = model.sample_actions(*obs, b['task_id'], b['dt_stride'], steps=16, generator=gen)
            else:
                pa, _ = model.sample_cd_jepa(obs, b['task_id'], b['dt_stride'], steps=16, mask_jepa=False, generator=gen)
        wp4_s1.append(F.mse_loss(pa.float()[:, :4], b['act'][:, :4]).item())

        st_d = b['st0'].clone()
        st_d[..., :14] += 0.025 * torch.randn(st_d[..., :14].shape, device=device, generator=drift_gen)
        st_d[..., 14:28] += 0.15 * torch.randn(st_d[..., 14:28].shape, device=device, generator=drift_gen)
        obs_d = (b['pc0'], b['dg0'], b['dc0'], st_d)
        gend = torch.Generator(device=device).manual_seed(999)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            if mode == 'dp3_mv_dino':
                pd_a, _ = model.sample_actions(*obs_d, b['task_id'], b['dt_stride'], steps=16, generator=gend)
            else:
                pd_a, _ = model.sample_cd_jepa(obs_d, b['task_id'], b['dt_stride'], steps=16, mask_jepa=False, generator=gend)
        wp4_drift.append(F.mse_loss(pd_a.float()[:, :4], b['act'][:, :4]).item())

        if mode in ('cd_jepa', 'direct'):
            genm = torch.Generator(device=device).manual_seed(999)
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                pm, _ = model.sample_cd_jepa(obs_d, b['task_id'], b['dt_stride'], steps=16, mask_jepa=True, generator=genm)
                z_pol, z_wm, pc_s, st_s = model._encode_obs(obs, b['task_id'], b['dt_stride'], use_wm=True)
                mp, sp, pt, _ = model.belief_filter(pc_s, st_s)
                cr = model.current_fut_repr(z_wm)
                B = b['act'].shape[0]
                t_cf = torch.full((B,), 0.45, device=device)
                x_cf = 0.55 * b['act_bad'] + 0.45 * torch.randn_like(b['act'])
                vb = model.dit(x_cf, t_cf, z_pol, b['dt_stride'], mu_psi=mp, sigma_psi=sp)
            wp4_msk.append(F.mse_loss(pm.float()[:, :4], b['act'][:, :4]).item())

            g_diag = model.world.compute_counterfactual_guidance(
                z_wm, mp, sp, pt, cr, x_cf, vb, t_cf, b['task_id'], b['dt_stride']
            )
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                d_cd, _ = model.dit.project_counterfactual_dir(
                    x_cf, g_diag['a0'].to(x_cf.dtype), g_diag['d_pot'].to(x_cf.dtype),
                    t_cf, z_pol, b['dt_stride'], mp, sp, g_diag['fb_raw'].to(x_cf.dtype),
                )
            diff_w = b['act'] - g_diag['a0'].to(b['act'].dtype)
            d_star = diff_w / diff_w.norm(dim=(1, 2), keepdim=True).clamp(min=1e-4)
            cos_raw.append((g_diag['d_pot_unit'].float() * d_star.float()).sum(dim=(1, 2)).mean().item())
            cos_proj.append((d_cd.float() * d_star.float()).sum(dim=(1, 2)).mean().item())

    model.train()
    out = {
        'val_wp4_s1': round(float(np.mean(wp4_s1)), 5),
        'val_wp4_drift': round(float(np.mean(wp4_drift)), 5),
    }
    if wp4_msk:
        out['val_wp4_drift_masked'] = round(float(np.mean(wp4_msk)), 5)
        out['val_cos_raw'] = round(float(np.mean(cos_raw)), 4)
        out['val_cos_proj'] = round(float(np.mean(cos_proj)), 4)
        out['mp_gain'] = round(float(torch.tanh(model.dit.mp_gain).item()), 4)
    return out


def _make_warmup_cosine(opt, total_steps: int, warmup_steps: int = 600, min_ratio: float = 0.03):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('dp3_mv_dino', 'action', 'aux', 'direct', 'cd_jepa'), required=True)
    p.add_argument('--base-dino-dir', type=Path, required=True)
    p.add_argument('--cd-dir', type=Path, required=True)
    p.add_argument('--handover-aug-h5', type=Path, default=None)
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--init-slot-from-aux', type=Path, default=None)
    p.add_argument('--mask-prob', type=float, default=0.15)
    p.add_argument('--pretrain-steps', type=int, default=4500)
    p.add_argument('--policy-steps', type=int, default=16000)
    p.add_argument('--batch-size', type=int, default=48)
    p.add_argument('--dim', type=int, default=384)
    p.add_argument('--dec-dim', type=int, default=32)
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--lr', type=float, default=2.5e-4)
    p.add_argument('--ema-decay', type=float, default=0.995)
    p.add_argument('--seed', type=int, default=2026)
    a = p.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda')
    a.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    fit_tr, fit_eq, fit_bif, fit_src = load_rt_cd_split(
        a.base_dino_dir, a.cd_dir, 'fit', a.phase4_root, handover_aug_h5=a.handover_aug_h5
    )
    val_tr, val_eq, val_bif, val_src = load_rt_cd_split(
        a.base_dino_dir, a.cd_dir, 'development', a.phase4_root
    )
    fit_ds = RoboTwinCDDataset(fit_tr, fit_eq, fit_bif, fit_src)
    val_ds = RoboTwinCDDataset(val_tr, val_eq, val_bif, val_src)

    st_cat = np.concatenate([t.state for t in fit_tr if not t.is_corrupt_rand], axis=0)
    ph_cat = np.concatenate([t.phys for t in fit_tr if not t.is_corrupt_rand], axis=0)
    st_m, st_s = st_cat.mean(0).astype(np.float32), np.maximum(st_cat.std(0), 1e-2).astype(np.float32)
    ph_m, ph_s = ph_cat.mean(0).astype(np.float32), np.maximum(ph_cat.std(0), 1e-2).astype(np.float32)

    t_counts = {t: len(fit_ds.policy_by_task.get(t, ())) for t in POLICY_TASKS_4}
    print(f"[RT-CD-{a.mode}] Loaded in {time.time()-t0:.1f}s: fit={len(fit_tr)} (corrupt_filt={fit_ds.n_corrupt_filtered}), "
          f"policy={t_counts}, cf_equiv={len(fit_ds.cf_equiv)}, cf_bifurc={len(fit_ds.cf_bifurc)}", flush=True)

    if a.mode == 'dp3_mv_dino':
        model = DP3MultiViewDINOPolicyV52(state_dim=STATE_DIM_V52, action_dim=14, horizon=HORIZON_V52, num_tasks=8).to(device)
    else:
        model = CDJEPARoboTwinPolicy(
            mode=a.mode, state_dim=STATE_DIM_V52, action_dim=14, dim=a.dim, num_slots=10,
            patches_per_view=32, horizon=HORIZON_V52, num_horizons=4, dec_dim=a.dec_dim,
            phys_dim=PHYS_DIM_V52, depth=a.depth, num_tasks=8,
        ).to(device)
    model.set_norm_stats(st_m, st_s, ph_m, ph_s)
    print(f"[RT-CD-{a.mode}] Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    rng = np.random.default_rng(a.seed)

    wm_metrics = {}
    if a.mode in ('cd_jepa', 'direct', 'aux') and a.pretrain_steps > 0:
        wm_params = [
            p for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith('dit.')
            and not n.startswith('encoder.dense_pt_mlp.') and not n.startswith('encoder.prec_')
        ]
        opt1 = torch.optim.AdamW(wm_params, lr=a.lr, weight_decay=1e-4)
        sch1 = _make_warmup_cosine(opt1, a.pretrain_steps, warmup_steps=300)
        best_s1_sc, best_s1_sd = 1e9, None
        for step in range(1, a.pretrain_steps + 1):
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss, ld = stage1_cd_step(model, fit_ds, rng, device, a.batch_size, a.mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm_params, 2.0)
            opt1.step(); sch1.step()
            if a.mode in ('cd_jepa', 'aux'):
                model.update_ema(decay=0.994)
            if step % 500 == 0 or step == a.pretrain_steps:
                wm_m = eval_cd_world(model, val_ds, device, a.mode)
                print(f"[RT-CD-{a.mode}] stage1 {step}/{a.pretrain_steps} loss={loss.item():.4f} {ld} {wm_m} ({time.time()-t0:.0f}s)", flush=True)
                if a.mode in ('cd_jepa', 'direct') and wm_m and step >= 1500:
                    s1_sc = (0.5 * wm_m['val_phys_err']
                             + 0.08 * (1.0 - wm_m['val_cf_branch_acc'])
                             + 0.08 * (1.0 - wm_m['val_cf_rank_acc'])
                             - 0.02 * wm_m['val_r_dec_gap'])
                    if s1_sc < best_s1_sc:
                        best_s1_sc = s1_sc
                        best_s1_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_s1_sd is not None:
            model.load_state_dict(best_s1_sd)
            print(f"[RT-CD-{a.mode}] RESTORED BEST STAGE-1 SNAPSHOT (score={best_s1_sc:.4f})!", flush=True)
        model.freeze_world_snapshot()
        wm_metrics = eval_cd_world(model, val_ds, device, a.mode)
        print(f"[RT-CD-{a.mode}] FROZEN WORLD SNAPSHOT: {wm_metrics}", flush=True)

    if a.init_slot_from_aux is not None and a.init_slot_from_aux.exists() and a.mode in ('cd_jepa', 'direct'):
        aux_sd = torch.load(a.init_slot_from_aux, map_location=device, weights_only=False)['weights']
        enc_sd = {k[len('encoder.'):]: v.clone() for k, v in aux_sd.items() if k.startswith('encoder.')}
        model.encoder.load_state_dict(enc_sd, strict=True)
        dit_cur = model.dit.state_dict()
        for k, v in aux_sd.items():
            if k.startswith('dit.'):
                dk = k[len('dit.'):]
                if dk in dit_cur and dit_cur[dk].shape == v.shape:
                    dit_cur[dk] = v.clone()
        model.dit.load_state_dict(dit_cur, strict=True)
        print(f"[RT-CD-{a.mode}] WARM-STARTED AISA ENCODER + BASE DIT FROM {a.init_slot_from_aux.name}!", flush=True)

    if a.mode == 'dp3_mv_dino':
        all_pol_params = [p for p in model.parameters() if p.requires_grad]
        opt2 = torch.optim.AdamW(all_pol_params, lr=a.lr, weight_decay=1e-4)
    else:
        slot_p = list(model.encoder.slot_enc.parameters())
        prec_p = [p for n, p in model.encoder.named_parameters() if not n.startswith('slot_enc.')]
        dit_base_p = [p for n, p in model.dit.named_parameters() if not n.startswith(('riem_', 'mp_', 'belief_'))]
        dit_cd_p = [p for n, p in model.dit.named_parameters() if n.startswith(('riem_', 'mp_', 'belief_'))]
        warm = (a.init_slot_from_aux is not None and a.mode in ('cd_jepa', 'direct'))
        slot_lr = a.lr * 0.35 if a.mode in ('cd_jepa', 'direct', 'aux') else a.lr
        base_lr = a.lr * 0.45 if warm else a.lr
        opt2 = torch.optim.AdamW([
            {'params': slot_p, 'lr': slot_lr},
            {'params': prec_p, 'lr': base_lr},
            {'params': dit_base_p, 'lr': base_lr},
            {'params': dit_cd_p, 'lr': a.lr},
        ], weight_decay=1e-4)
        all_pol_params = slot_p + prec_p + dit_base_p + dit_cd_p

    sch2 = _make_warmup_cosine(opt2, a.policy_steps, warmup_steps=600)
    ema_model = copy.deepcopy(model).eval()
    for p_e in ema_model.parameters():
        p_e.requires_grad_(False)

    history, best_score = [], 1e9
    for step in range(1, a.policy_steps + 1):
        opt2.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            loss, pd = stage2_cd_step(model, fit_ds, rng, device, a.batch_size, a.mode, step=step, mask_prob=a.mask_prob)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_pol_params, 2.0)
        opt2.step(); sch2.step()
        update_ema_weights(ema_model, model, decay=min(a.ema_decay, (1.0 + step) / (10.0 + step)))

        if step % 2000 == 0 or step == a.policy_steps:
            val_m = eval_cd_offline(ema_model, val_ds, device, a.mode)
            val_m.update(wm_metrics)
            history.append(dict(step=step, elapsed_s=round(time.time() - t0, 1), **pd, **val_m))
            print(f"[RT-CD-{a.mode}] stage2 {step}/{a.policy_steps} {pd} | s1={val_m['val_wp4_s1']:.4f} "
                  f"drift={val_m['val_wp4_drift']:.4f} d_msk={val_m.get('val_wp4_drift_masked', 0):.4f} "
                  f"cos_r={val_m.get('val_cos_raw', 0):.3f} cos_p={val_m.get('val_cos_proj', 0):.3f} "
                  f"g_mp={val_m.get('mp_gain', 0):.3f} ({time.time()-t0:.0f}s)", flush=True)
            ckpt = dict(version='cd_jepa_v2', mode=a.mode, state_dim=STATE_DIM_V52, action_dim=14,
                        dim=a.dim, depth=a.depth, num_slots=10, patches_per_view=32,
                        horizon=HORIZON_V52, num_horizons=4, dec_dim=a.dec_dim, phys_dim=PHYS_DIM_V52,
                        num_tasks=8, seed=a.seed, weights=ema_model.state_dict(), val=val_m)
            sc = 0.50 * val_m['val_wp4_s1'] + 0.50 * val_m['val_wp4_drift'] - 0.015 * val_m.get('val_cos_proj', 0.0)
            if sc < best_score:
                best_score = sc
                torch.save(ckpt, a.out / f'{a.mode}_best.pt')

    (a.out / f'{a.mode}_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    print(f"[RT-CD-{a.mode}] DONE in {time.time()-t0:.1f}s best_score={best_score:.5f}", flush=True)


if __name__ == '__main__':
    main()
