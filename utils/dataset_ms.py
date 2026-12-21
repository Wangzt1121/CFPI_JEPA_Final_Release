"""Unified Multi-Task & Counterfactual ManiSkill 3D Dataset Loader for OC-CJAD.

Loads into RAM (float16 point clouds -> <1 GB total for 3,000+ trajectories):
  1. Official `robot_phase4_v1` fit split (ManiSkill PickCube + StackCube, ~2,354 trajs)
     for multi-task 3D object-centric JEPA world-model & counterfactual dynamics.
  2. High-value RFT StackCube counterfactual & normal trajectories (`data_stack_rft_v2`),
     split strictly by seed into fit (80 seeds) and offline val (16 seeds), never touching
     any development or reserved evaluation seeds.

Strictly enforces exact causal alignment:
  obs_frames[0] = state BEFORE action[0]; obs_frames[k+1] = state AFTER action[k].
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
TASK_MAP = {'stack': 0, 'pick': 1}


def _pack_phys(obj_pos, obj_quat, tcp, grasp, progress):
    # (T, 12): obj_pos(3), obj_quat(4), (tcp - obj_pos)(3), grasp(1), progress(1)
    return np.concatenate([
        obj_pos.astype(np.float32),
        obj_quat.astype(np.float32),
        (tcp - obj_pos).astype(np.float32),
        grasp.astype(np.float32)[..., None],
        progress.astype(np.float32)[..., None],
    ], axis=-1)


class Trajectory:
    __slots__ = (
        'task_id', 'seed', 'arm', 'source_key', 'T', 'is_rft',
        'pc_seq', 'state_seq', 'actions', 'expert', 'phys', 'grasp', 'progress', 'end_success',
    )

    def __init__(self, task_id, seed, arm, source_key, pc_seq, state_seq, actions,
                 expert, phys, grasp, progress, end_success, is_rft=False):
        # pc_seq: (H0 + T, 512, 6) float16, where index (H0 - 1 + t) is observation BEFORE actions[t]
        # state_seq: (H0 + T, 32) float32
        self.task_id = int(task_id)
        self.seed = int(seed)
        self.arm = str(arm)
        self.source_key = str(source_key)
        self.T = int(actions.shape[0])
        self.is_rft = bool(is_rft)
        self.pc_seq = pc_seq        # (HIST_LEN + T, 512, 6) float16
        self.state_seq = state_seq  # (HIST_LEN + T, 32) float32
        self.actions = actions.astype(np.float32)      # (T, 4)
        self.expert = expert.astype(bool)              # (T,)
        self.phys = phys.astype(np.float32)            # (T, 12) post-action physical state
        self.grasp = grasp.astype(np.float32)          # (T,)
        self.progress = progress.astype(np.float32)    # (T,)
        self.end_success = float(end_success)

    def window(self, t: int):
        """Return 4-frame causal history ending at decision time t (0 <= t <= T)."""
        # Index in seq for decision time t is (HIST_LEN - 1 + t); window is [t : t + HIST_LEN]
        t_c = min(max(int(t), 0), self.T)
        return self.pc_seq[t_c:t_c + HIST_LEN], self.state_seq[t_c:t_c + HIST_LEN]

    def action_chunk(self, t: int):
        idx = np.minimum(np.arange(t, t + HORIZON), self.T - 1)
        return self.actions[idx]


def _pad_hist(arr, target_len=HIST_LEN):
    # arr: (L, ...) -> pad on the left by repeating arr[0] if L < target_len, else take last target_len
    L = arr.shape[0]
    if L >= target_len:
        return arr[-target_len:]
    pad = np.repeat(arr[:1], target_len - L, axis=0)
    return np.concatenate([pad, arr], axis=0)


def load_rft_dir(rft_dir: Path, seed_filter=None, max_seeds=None):
    """Load RFT counterfactual HDF5 files from `rft_dir`."""
    trajs = []
    cf_groups = {}
    h5_files = sorted(rft_dir.glob('*.h5'))
    seen_seeds = set()
    for fp in h5_files:
        with h5py.File(fp, 'r') as f:
            if not f.attrs.get('complete', False):
                continue
            task = str(f.attrs['task'])
            task_id = TASK_MAP[task]
            seeds = f['seeds'][()]
            hist_pc = f['history_pc'][()]      # (B, H, 512, 6)
            hist_prop = f['history_prop'][()]  # (B, H, 25)
            hist_goal = f['history_goal'][()]  # (B, H, 3) or (B, 3)
            hist_prev = f['history_prev'][()]  # (B, H, 4)
            if hist_goal.ndim == 2:
                hist_goal = np.repeat(hist_goal[:, None, :], hist_prop.shape[1], axis=1)
            hist_state = np.concatenate([hist_prop, hist_goal, hist_prev], axis=-1).astype(np.float32)

            has_norm = 'normal_init_pc' in f
            if has_norm:
                n_pc0 = f['normal_init_pc'][()]
                n_prop0 = f['normal_init_prop'][()]
                n_goal0 = f['normal_init_goal'][()]

            arms = [k for k in f.keys() if isinstance(f[k], h5py.Group)]
            for bi, seed in enumerate(seeds):
                seed = int(seed)
                if seed_filter is not None and not seed_filter(seed):
                    continue
                if max_seeds is not None and seed not in seen_seeds and len(seen_seeds) >= max_seeds:
                    continue
                seen_seeds.add(seed)

                hpc = _pad_hist(hist_pc[bi]).astype(np.float16)
                hst = _pad_hist(hist_state[bi]).astype(np.float32)

                for arm in arms:
                    g = f[arm]
                    pc = g['pc'][bi].astype(np.float16)
                    prop = g['prop'][bi].astype(np.float32)
                    goal = g['goal'][bi].astype(np.float32)
                    act = g['action'][bi].astype(np.float32)
                    expert = g['expert'][bi].astype(bool)
                    succ = g['success'][bi].astype(bool)
                    obj_pos = g['obj_pos'][bi].astype(np.float32)
                    obj_quat = g['obj_quat'][bi].astype(np.float32)
                    goal_pos = g['goal_pos'][bi].astype(np.float32)
                    tcp = g['tcp'][bi].astype(np.float32)
                    grasp = g['grasp'][bi].astype(bool)
                    dist0 = np.linalg.norm(obj_pos[0] - goal_pos[0])
                    prog = (dist0 - np.linalg.norm(obj_pos - goal_pos, axis=-1)).astype(np.float32)
                    phys = _pack_phys(obj_pos, obj_quat, tcp, grasp, prog)

                    st = np.concatenate([prop, goal, act], axis=-1).astype(np.float32)
                    is_normal = arm.startswith('normal_')
                    if is_normal and has_norm:
                        s0 = np.concatenate([n_prop0[bi], n_goal0[bi], np.zeros(4, np.float32)], axis=-1)
                        pc_seq = np.concatenate([np.repeat(n_pc0[bi][None], HIST_LEN, 0).astype(np.float16), pc], axis=0)
                        st_seq = np.concatenate([np.repeat(s0[None], HIST_LEN, 0).astype(np.float32), st], axis=0)
                        skey = f'rft/{task}/{seed}/normal'
                    else:
                        pc_seq = np.concatenate([hpc, pc], axis=0)
                        st_seq = np.concatenate([hst, st], axis=0)
                        skey = f'rft/{task}/{seed}/step16'

                    idx = len(trajs)
                    trajs.append(Trajectory(
                        task_id=task_id, seed=seed, arm=arm, source_key=skey,
                        pc_seq=pc_seq, state_seq=st_seq, actions=act, expert=expert,
                        phys=phys, grasp=grasp, progress=prog, end_success=bool(succ[-1]), is_rft=True
                    ))
                    cf_groups.setdefault(skey, []).append(idx)
    return trajs, cf_groups


def load_phase4_ms(phase4_root: Path, split: str = 'fit', tasks=('stack', 'pick')):
    """Load official robot_phase4_v1 ManiSkill trajectories (read-only)."""
    roots = {
        1: phase4_root / 'high_value_20261119',
        2: phase4_root / 'robot_phase2',
        3: phase4_root / 'robot_phase3',
        4: phase4_root / 'robot_phase4',
    }
    manifest = phase4_root / 'robot_phase4' / 'manifest.jsonl'
    # Group manifest rows by (generation, path, step) to open each HDF5 file once
    by_file = {}
    with manifest.open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('platform') != 'ManiSkill' or r.get('split') != split or r.get('task') not in tasks:
                continue
            key = (int(r['generation']), r['path'], int(r['step']), r['task'])
            by_file.setdefault(key, []).append(r)

    trajs = []
    cf_groups = {}
    for (gen, relpath, step, task), rows in sorted(by_file.items()):
        fp = roots[gen] / relpath
        if not fp.exists():
            continue
        task_id = TASK_MAP[task]
        step_key = f'step{step}'
        with h5py.File(fp, 'r') as f:
            if step_key not in f:
                continue
            sg = f[step_key]
            hist_pc = sg['history_pc'][()]      # (B, 2, 512, 6)
            hist_prop = sg['history_prop'][()]  # (B, 2, 25)
            hist_prev = sg['history_prev'][()]  # (B, 2, 4)
            hist_goal = sg['goal'][()]          # (B, 3)
            if hist_goal.ndim == 2:
                hist_goal = np.repeat(hist_goal[:, None, :], hist_prop.shape[1], axis=1)
            hist_state = np.concatenate([hist_prop, hist_goal, hist_prev], axis=-1).astype(np.float32)

            # Group rows by branch so we read each dataset chunk once
            by_branch = {}
            for r in rows:
                by_branch.setdefault(r['branch'], []).append(r)

            for branch, brows in by_branch.items():
                if branch not in sg:
                    continue
                bg = sg[branch]
                pc_all = bg['pointcloud'][()]
                prop_all = bg['proprio'][()]
                goal_all = bg['goal'][()]
                act_all = bg['action'][()]
                pos_all = bg['position'][()]
                quat_all = bg['quaternion'][()]
                prog_all = bg['progress_m'][()]
                grasp_all = bg['grasp'][()]
                succ_all = bg['success'][()]

                for r in brows:
                    bi = int(r['index'])
                    seed = int(r['seed'])
                    hpc = _pad_hist(hist_pc[bi]).astype(np.float16)
                    hst = _pad_hist(hist_state[bi]).astype(np.float32)
                    pc = pc_all[bi].astype(np.float16)
                    prop = prop_all[bi].astype(np.float32)
                    goal = goal_all[bi].astype(np.float32)
                    act = act_all[bi].astype(np.float32)
                    tcp = prop[:, 18:21]
                    phys = _pack_phys(pos_all[bi], quat_all[bi], tcp, grasp_all[bi], prog_all[bi])

                    st = np.concatenate([prop, goal, act], axis=-1).astype(np.float32)
                    pc_seq = np.concatenate([hpc, pc], axis=0)
                    st_seq = np.concatenate([hst, st], axis=0)
                    is_teacher = branch.startswith('teacher')
                    T = act.shape[0]
                    expert = np.zeros(T, dtype=bool)
                    if is_teacher:
                        if branch == 'teacher_suffix':
                            expert[:] = True
                        elif branch == 'teacher_chunk':
                            expert[:4] = True
                        else:
                            try:
                                k = int(branch.split('_')[1])
                                expert[:k] = True
                            except Exception:
                                pass

                    skey = f'p4/{task}/{seed}/step{step}'
                    idx = len(trajs)
                    trajs.append(Trajectory(
                        task_id=task_id, seed=seed, arm=branch, source_key=skey,
                        pc_seq=pc_seq, state_seq=st_seq, actions=act, expert=expert,
                        phys=phys, grasp=grasp_all[bi], progress=prog_all[bi],
                        end_success=bool(succ_all[bi, -1]), is_rft=False
                    ))
                    cf_groups.setdefault(skey, []).append(idx)
    return trajs, cf_groups


class ManiSkillMultiTaskDataset:
    """In-memory fast sampler supporting policy batches, world-model batches, and paired CF batches."""

    def __init__(self, trajs, cf_groups, target_task_id=0, include_phase4_policy=True):
        self.trajs = trajs
        self.target_task_id = target_task_id

        # 1. Policy samples: (traj_idx, t) for successful expert actions of the target task
        self.policy_samples = []
        for idx, tr in enumerate(trajs):
            if tr.task_id != target_task_id:
                continue
            if not (tr.end_success > 0.5):
                continue
            if (not tr.is_rft) and (not include_phase4_policy):
                continue
            for t in range(tr.T - 1):
                if tr.expert[t]:
                    self.policy_samples.append((idx, t))

        # 2. All-trajectory world-model samples (ALL tasks, ALL arms, success & failure)
        self.wm_samples = []
        for idx, tr in enumerate(trajs):
            for t in range(tr.T - 2):
                self.wm_samples.append((idx, t))

        # 3. Same-state counterfactual branch pairs (at fork t=0 where obs is 100% identical!)
        # Plus outcome-contrasting pairs for counterfactual value ranking!
        self.cf_pairs_all = []
        self.cf_pairs_outcome = []
        for skey, idxs in cf_groups.items():
            if len(idxs) < 2:
                continue
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    a, b = idxs[i], idxs[j]
                    ta, tb = trajs[a], trajs[b]
                    # Skip duplicate identical actions (e.g., anchor vs repeat)
                    if np.max(np.abs(ta.actions[:4] - tb.actions[:4])) < 1e-3:
                        continue
                    self.cf_pairs_all.append((a, b))
                    if ta.end_success != tb.end_success:
                        win, lose = (a, b) if ta.end_success > tb.end_success else (b, a)
                        self.cf_pairs_outcome.append((win, lose))
                    elif abs(ta.progress[min(7, ta.T - 1)] - tb.progress[min(7, tb.T - 1)]) > 0.02:
                        p_a = ta.progress[min(7, ta.T - 1)]
                        p_b = tb.progress[min(7, tb.T - 1)]
                        win, lose = (a, b) if p_a > p_b else (b, a)
                        self.cf_pairs_outcome.append((win, lose))

        self.policy_samples = np.asarray(self.policy_samples, dtype=np.int32)
        self.wm_samples = np.asarray(self.wm_samples, dtype=np.int32)
        self.cf_pairs_all = np.asarray(self.cf_pairs_all, dtype=np.int32)
        self.cf_pairs_outcome = np.asarray(self.cf_pairs_outcome, dtype=np.int32)

    def _collate_items(self, items, device, augment=False):
        B = len(items)
        pc0 = np.empty((B, HIST_LEN, 512, 6), np.float32)
        st0 = np.empty((B, HIST_LEN, 32), np.float32)
        pc4 = np.empty((B, HIST_LEN, 512, 6), np.float32)
        st4 = np.empty((B, HIST_LEN, 32), np.float32)
        pc8 = np.empty((B, HIST_LEN, 512, 6), np.float32)
        st8 = np.empty((B, HIST_LEN, 32), np.float32)
        act = np.empty((B, HORIZON, 4), np.float32)
        phys_cur = np.empty((B, 12), np.float32)
        phys_fut = np.empty((B, 2, 12), np.float32)
        labels = np.empty((B, 5), np.float32)  # [end_succ, grasp4, grasp8, prog4, prog8]
        task_id = np.empty((B,), np.int64)

        for i, (idx, t) in enumerate(items):
            tr = self.trajs[idx]
            p0, s0 = tr.window(t)
            t4 = min(t + 4, tr.T)
            t8 = min(t + 8, tr.T)
            p4, s4 = tr.window(t4)
            p8, s8 = tr.window(t8)
            pc0[i], st0[i] = p0, s0
            pc4[i], st4[i] = p4, s4
            pc8[i], st8[i] = p8, s8
            act[i] = tr.action_chunk(t)

            i0 = min(max(t - 1, 0), tr.T - 1)
            i4 = min(t + 3, tr.T - 1)
            i8 = min(t + 7, tr.T - 1)
            phys_cur[i] = tr.phys[i0]
            phys_fut[i, 0] = tr.phys[i4]
            phys_fut[i, 1] = tr.phys[i8]
            labels[i] = (tr.end_success, tr.grasp[i4], tr.grasp[i8],
                         np.clip(tr.progress[i4] * 4.0, -1.0, 2.0),
                         np.clip(tr.progress[i8] * 4.0, -1.0, 2.0))
            task_id[i] = tr.task_id

        out = {
            'pc0': torch.from_numpy(pc0).to(device, non_blocking=True),
            'st0': torch.from_numpy(st0).to(device, non_blocking=True),
            'pc4': torch.from_numpy(pc4).to(device, non_blocking=True),
            'st4': torch.from_numpy(st4).to(device, non_blocking=True),
            'pc8': torch.from_numpy(pc8).to(device, non_blocking=True),
            'st8': torch.from_numpy(st8).to(device, non_blocking=True),
            'act': torch.from_numpy(act).to(device, non_blocking=True),
            'phys_cur': torch.from_numpy(phys_cur).to(device, non_blocking=True),
            'phys_fut': torch.from_numpy(phys_fut).to(device, non_blocking=True),
            'labels': torch.from_numpy(labels).to(device, non_blocking=True),
            'task_id': torch.from_numpy(task_id).to(device, non_blocking=True),
        }
        if augment:
            # Small kinematically-safe sensor noise on current observation only
            out['pc0'][..., :3] += torch.randn_like(out['pc0'][..., :3]) * 0.0015
            out['pc0'][..., 3:6] = (out['pc0'][..., 3:6] + torch.randn_like(out['pc0'][..., 3:6]) * 0.015).clamp(0.0, 1.0)
        return out

    def sample_policy(self, batch_size: int, rng: np.random.Generator, device, augment=True):
        sel = rng.integers(0, len(self.policy_samples), size=batch_size)
        return self._collate_items(self.policy_samples[sel], device, augment=augment)

    def sample_wm(self, batch_size: int, rng: np.random.Generator, device, augment=True):
        sel = rng.integers(0, len(self.wm_samples), size=batch_size)
        return self._collate_items(self.wm_samples[sel], device, augment=augment)

    def sample_cf_pairs(self, batch_size: int, rng: np.random.Generator, device, outcome_only=False, augment=True):
        pool = self.cf_pairs_outcome if outcome_only else self.cf_pairs_all
        sel = rng.integers(0, len(pool), size=batch_size)
        pairs = pool[sel]
        # Fork state is t=0 for both branches -> 100% identical initial observation!
        b1 = self._collate_items([(int(a), 0) for a, _ in pairs], device, augment=augment)
        b2 = self._collate_items([(int(b), 0) for _, b in pairs], device, augment=False)
        # Ensure exact same augmented input observation for both branches of a pair!
        b2['pc0'] = b1['pc0'].clone()
        b2['st0'] = b1['st0'].clone()
        return b1, b2
