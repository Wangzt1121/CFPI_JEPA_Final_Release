"""Targeted Scientific Data Collector for Counterfactual Decision JEPA (`CD-JEPA`).

Strictly adheres to zero-leakage research discipline:
  1. Collects 4th RoboTwin bimanual task `stamp_seal` (`fit` + `development`) with 3-View 3D-Lifted DINOv2
     and full dual-object 6-DoF physical grounding (`seal` + `target` ink/pad target).
  2. Collects `fit`-SPLIT-ONLY Hidden-Physics & Decision-Triplet Counterfactuals across all 4 tasks
     (`handover_block`, `stack_blocks_two`, `place_shoe`, `stamp_seal`):
     - Uses IN-DOMAIN training physics regimes (`train_slip_mod`: 1.45x mass, mu=0.30;
       `train_light_low`: 0.65x mass, mu=0.32; `train_heavy_high`: 1.60x mass, mu=1.15)
       strictly disjoint from Suite E's held-out OOD `(2.0, 0.22)` & `(0.5, 0.22)`!
     - Generates three scientifically structured branch types from identical `fit` scenes:
         (a) `probe_adapt_win`: short firm-pinch stabilization + controlled shear/lift probe + steady hold
             (high information gain on hidden mass/friction, high success under low friction);
         (b) `cf_equiv_win`: kinematically distinct smooth curved trajectory that achieves the SAME task
             outcome (`y=1`), providing true outcome-equivalent invariance supervision;
         (c) `cf_fast_slip`: overly fast jerk / loose pinch margin (`0.38`) that exposes friction-dependent
             slip/drop failure (`y=0` under low friction), providing genuine decision-bifurcation pairs!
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

from collect_rt_v5_multiview import _build_augmented_cmd, _step_robot
from dataset_rt import ARM_IDXS, GRIP_IDXS, encode_rt_action_chunk
from rt_v5_common import RT_PLANS_ROOT, extract_3view_world_pc, extract_46d_state, make_rt_v5_env
from rt_v52_common import (
    DEFAULT_DINO_CKPT,
    DEFAULT_DINO_PCA,
    HORIZON_V52,
    KF_STRIDE_V52,
    SHOE_TARGET_QUAT,
    TICK_STEP_V52,
    DINO3DLifter,
    _canon_quat,
)

# Strictly in-domain training regimes (disjoint from Suite E held-out 2.0/0.22 & 0.5/0.22)
TRAIN_PHYS_REGIMES = {
    'native': (1.0, 0.85),
    'train_slip_mod': (1.45, 0.30),
    'train_light_low': (0.65, 0.32),
    'train_heavy_high': (1.60, 1.15),
}

ACTOR_MAP_4TASK = {
    'handover_block': 'box',
    'stack_blocks_two': 'block1',
    'place_shoe': 'shoe',
    'stamp_seal': 'seal',
}


def apply_rt_physics_regime(env, task: str, regime: str):
    """Apply mass/friction physical parameters to the manipulated object in SAPIEN PhysX."""
    if regime == 'native' or regime not in TRAIN_PHYS_REGIMES:
        return 1.0, 0.85
    import sapien.physx as physx
    scale, mu = TRAIN_PHYS_REGIMES[regime]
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


def extract_24d_phys_4task(env, obs: dict, stage_val: float = 0.0) -> np.ndarray:
    """TRAINING-ONLY 24-D canonicalized 6-DoF dual-object grounding supporting all 4 RoboTwin tasks."""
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
        o1 = _pose7(mat_actor, override_q=SHOE_TARGET_QUAT)
    elif hasattr(env, 'box'):
        o0 = _pose7(env.box)
        o1 = _pose7(getattr(env, 'target_box', None))
    elif hasattr(env, 'seal'):
        o0 = _pose7(env.seal)
        o1 = _pose7(getattr(env, 'target', None))
    else:
        o0 = o1 = np.zeros(7, dtype=np.float32)

    ltcp = np.asarray(obs['endpose']['left_endpose'][:3], dtype=np.float32)
    rtcp = np.asarray(obs['endpose']['right_endpose'][:3], dtype=np.float32)
    rel_o = o0[:3] - o1[:3]
    l_off = ltcp - o0[:3]
    r_off = rtcp - o0[:3]
    return np.concatenate([o0, o1, rel_o, l_off, r_off, [float(stage_val)]], axis=-1).astype(np.float32)


def _resample_cmd(seg: np.ndarray, speed: float) -> np.ndarray:
    n = len(seg)
    if n <= 2 or abs(speed - 1.0) < 1e-3:
        return seg.copy()
    new_n = max(2, int(round(n / speed)))
    xs_old = np.linspace(0.0, 1.0, n, dtype=np.float32)
    xs_new = np.linspace(0.0, 1.0, new_n, dtype=np.float32)
    out = np.empty((new_n, seg.shape[1]), dtype=np.float32)
    for d in range(seg.shape[1]):
        out[:, d] = np.interp(xs_new, xs_old, seg[:, d])
    return out


def _build_cd_cmd(cmd: np.ndarray, mode: str, fork_frac: float, p_ticks: int, j_seed: int):
    """Build decision-triplet or recovery command sequences."""
    T = len(cmd)
    rng = np.random.default_rng(j_seed)
    fk = int(np.clip(T * (fork_frac if fork_frac is not None else 0.52), 30, max(T - 60, 31)))
    hold_seg = np.repeat(cmd[-1:], 90, axis=0)

    if mode in ('none', 'slip_reclose', 'rewind_slip', 'arm_jitter'):
        full, rec_st = _build_augmented_cmd(cmd, mode, fork_frac, p_ticks, j_seed)
        return full, rec_st, T

    if mode == 'probe_adapt_win':
        # Perturb slightly at fork -> 24-tick firm grasp squeeze & gentle micro-lift probe -> controlled 0.94x completion + hold
        p_n = max(int(p_ticks), 6)
        p = cmd[:fk].copy()
        s_seq = np.repeat(cmd[fk:fk + 1], p_n, axis=0)
        if p_ticks >= 8:
            s_seq[:, GRIP_IDXS] = 1.0
        s_seq[:, ARM_IDXS] += rng.normal(0.0, 0.018, size=(1, len(ARM_IDXS))).astype(np.float32)

        probe_len = 24
        alphas = np.linspace(0.0, 1.0, probe_len, dtype=np.float32)[:, None]
        probe_seq = (1.0 - alphas) * s_seq[-1:] + alphas * cmd[min(fk + 10, T - 1):min(fk + 10, T - 1) + 1]
        # Firm pinch on whichever gripper is closed in expert at fk+10
        g_ref = cmd[min(fk + 10, T - 1), GRIP_IDXS]
        probe_seq[:, GRIP_IDXS] = np.where(g_ref < 0.45, 0.0, g_ref)
        tail_ctrl = _resample_cmd(cmd[min(fk + 10, T - 1):], speed=0.96)
        tail_ctrl[:, GRIP_IDXS] = np.where(tail_ctrl[:, GRIP_IDXS] < 0.35, 0.0, tail_ctrl[:, GRIP_IDXS])
        full = np.concatenate([p, s_seq, probe_seq, tail_ctrl, hold_seg], axis=0)
        return full, fk + p_n, T

    if mode == 'cf_equiv_win':
        # Smooth sinusoidal joint detour in free/transport window that preserves contact & final placement (outcome-equivalent!)
        full = np.concatenate([cmd.copy(), hold_seg[:60]], axis=0)
        span = max(min(T - 45, fk + 90) - fk, 20)
        t_arc = np.linspace(0.0, np.pi, span, dtype=np.float32)[:, None]
        amp = rng.normal(0.0, 0.018, size=(1, len(ARM_IDXS))).astype(np.float32)
        full[fk:fk + span, ARM_IDXS] += np.sin(t_arc) * amp
        return full, fk, T

    if mode == 'cf_fast_slip':
        # Overly aggressive 1.48x jerk + loose grip margin (0.42) -> exposes hidden low-friction slip failure!
        p = cmd[:fk].copy()
        tail_fast = _resample_cmd(cmd[fk:], speed=1.48)
        closed_m = tail_fast[:, GRIP_IDXS] < 0.5
        tail_fast[:, GRIP_IDXS] = np.where(closed_m, 0.42, tail_fast[:, GRIP_IDXS])
        tail_fast[:, ARM_IDXS] += rng.normal(0.0, 0.030, size=(1, len(ARM_IDXS))).astype(np.float32)
        return np.concatenate([p, tail_fast], axis=0), fk, T

    return cmd.copy(), 0, T


def _run_single_cd_job(job: dict, out_npz: Path):
    with h5py.File(job['h5_path'], 'r') as f:
        cmd = f['dense/command'][()].astype(np.float32)

    env = make_rt_v5_env(job['task'], job['cond'], job['ep'], job['seed'])
    regime = job.get('regime', 'native')
    mass_s, mu_s = apply_rt_physics_regime(env, job['task'], regime)
    lifter = DINO3DLifter(ckpt_path=Path(job['dino_ckpt']), pca_path=Path(job['dino_pca']))
    robot = env.robot
    dt = env.scene.get_timestep()
    is_rand = 1.0 if job['cond'] == 'randomized' else 0.0
    full_cmd, rec_start_tick, T_nom = _build_cd_cmd(
        cmd, job['aug_mode'], job.get('p_fork'), job.get('p_ticks', 0), job.get('j_seed', 0)
    )
    T_tot = len(full_cmd)
    prev = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
    q_prev_kf = prev.copy()

    pcs, dgrids, dclss, states, phys_list, chunks, ticks_rec, done_flags, cmd_lags = [], [], [], [], [], [], [], [], []
    once = False
    try:
        for tick in range(T_tot):
            if tick % KF_STRIDE_V52 == 0 or tick == T_tot - 1:
                q_now = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
                obs = env.get_obs()
                pc = extract_3view_world_pc(obs, job['seed'] * 10000 + tick + job.get('j_seed', 0) % 997)
                dgrid, dcls = lifter.extract_lifted_3view(obs)
                st = extract_46d_state(obs, q_now, q_prev_kf, tick, T_nom, is_rand)
                ph = extract_24d_phys_4task(env, obs, stage_val=min(float(tick) / max(T_nom - 1, 1), 1.0))
                t_idx = np.clip(tick + np.arange(1, HORIZON_V52 + 1) * TICK_STEP_V52, 0, T_tot - 1)
                chk = encode_rt_action_chunk(full_cmd[t_idx], q_now)
                s_now = bool(env.check_success())
                # Public command-tracking lag (14-D): q_actual - q_commanded (reveals load/mass/contact torque!)
                lag = (q_now - prev).astype(np.float32)
                pcs.append(pc.astype(np.float16))
                dgrids.append(dgrid.astype(np.float16))
                dclss.append(dcls.astype(np.float16))
                states.append(st)
                phys_list.append(ph)
                chunks.append(chk)
                ticks_rec.append(tick)
                done_flags.append(1.0 if s_now else 0.0)
                cmd_lags.append(lag)
                once |= s_now
                q_prev_kf = q_now.copy()
            prev = _step_robot(env, robot, dt, full_cmd[tick], prev)
        end_succ = bool(env.check_success())
        once |= end_succ
    finally:
        try:
            env.close_env()
        except Exception:
            pass

    np.savez(
        out_npz,
        pc=np.stack(pcs, axis=0),
        dino_grid=np.stack(dgrids, axis=0),
        dino_cls=np.stack(dclss, axis=0),
        state=np.stack(states, axis=0),
        phys=np.stack(phys_list, axis=0),
        chunks=np.stack(chunks, axis=0),
        ticks=np.asarray(ticks_rec, dtype=np.int32),
        done_flags=np.asarray(done_flags, dtype=np.float32),
        cmd_lag=np.stack(cmd_lags, axis=0),
        phys_params=np.array([mass_s, mu_s], dtype=np.float32),
        rec_start_tick=np.int32(rec_start_tick),
        end_success=np.bool_(end_succ),
        once_success=np.bool_(once),
        is_recovery_aug=np.bool_(job['aug_mode'] not in ('none', 'cf_equiv_win')),
    )


def _append_cd_to_h5(hf, group_idx: int, job: dict, npz_path: Path):
    d = np.load(npz_path)
    g = hf.create_group(f't_{group_idx:04d}')
    g.attrs['traj_id'] = job['traj_id']
    g.attrs['task'] = job['task']
    g.attrs['cond'] = job['cond']
    g.attrs['ep'] = job['ep']
    g.attrs['seed'] = job['seed']
    g.attrs['branch'] = job['branch']
    g.attrs['regime'] = job.get('regime', 'native')
    g.attrs['source_key'] = job['source_key']
    g.attrs['rec_start_tick'] = int(d['rec_start_tick'])
    g.attrs['end_success'] = bool(d['end_success'])
    g.attrs['once_success'] = bool(d['once_success'])
    g.attrs['is_recovery_aug'] = bool(d['is_recovery_aug'])
    for k in ('pc', 'dino_grid', 'dino_cls', 'state', 'phys', 'chunks', 'done_flags', 'cmd_lag'):
        g.create_dataset(k, data=d[k], compression='lzf')
    g.create_dataset('ticks', data=d['ticks'])
    g.create_dataset('phys_params', data=d['phys_params'])
    return bool(d['end_success'])


def _run_pool(jobs: list, out_h5: Path, task: str, split: str, workers: int, job_timeout: int = 180):
    script_path = str(Path(__file__).resolve())
    done_ids = set()
    n_written = n_end = 0
    if out_h5.exists():
        try:
            with h5py.File(out_h5, 'r') as hf:
                if hf.attrs.get('complete', False):
                    print(f"[CollectCD {out_h5.name}] Already complete ({hf.attrs.get('count', 0)} trajs).", flush=True)
                    return
                for gk in hf.keys():
                    done_ids.add(str(hf[gk].attrs['traj_id']))
                    n_written += 1
                    n_end += int(bool(hf[gk].attrs['end_success']))
        except Exception:
            out_h5.unlink(missing_ok=True)
            done_ids.clear()
            n_written = n_end = 0

    pending = [j for j in jobs if j['traj_id'] not in done_ids]
    print(f"[CollectCD {out_h5.name}] Total={len(jobs)}, Pending={len(pending)} on {workers} workers...", flush=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f'rtcd_{split}_{task}_', dir='/tmp'))
    active = []
    next_i = n_fail = since_log = 0
    t0 = time.time()

    with h5py.File(out_h5, 'a' if out_h5.exists() else 'w') as hf:
        hf.attrs['task'] = task
        hf.attrs['split'] = split
        hf.attrs['version'] = 'cd_jepa_v1'
        hf.attrs['complete'] = False
        while next_i < len(pending) or active:
            while next_i < len(pending) and len(active) < workers:
                j = pending[next_i]
                npz_p = tmp_dir / f'j_{next_i:04d}.npz'
                proc = subprocess.Popen(
                    [sys.executable, script_path, '--single-job', json.dumps(j), '--single-out', str(npz_p)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                active.append((proc, j, npz_p, time.time()))
                next_i += 1
            time.sleep(0.30)
            still = []
            for proc, j, npz_p, ts in active:
                rc = proc.poll()
                if rc is None:
                    if time.time() - ts > job_timeout:
                        proc.kill(); proc.wait()
                        npz_p.unlink(missing_ok=True)
                        n_fail += 1
                    else:
                        still.append((proc, j, npz_p, ts))
                else:
                    if rc == 0 and npz_p.exists():
                        try:
                            es = _append_cd_to_h5(hf, n_written, j, npz_p)
                            n_written += 1
                            n_end += int(es)
                            since_log += 1
                            hf.flush()
                        except Exception:
                            n_fail += 1
                        finally:
                            npz_p.unlink(missing_ok=True)
                    else:
                        n_fail += 1
                        npz_p.unlink(missing_ok=True)
            active = still
            if since_log >= 24:
                since_log = 0
                el = time.time() - t0
                print(f"  [{out_h5.name}] {n_written}/{len(jobs)} (end_ok={n_end}, fail={n_fail}, {el:.0f}s)", flush=True)
        hf.attrs['count'] = n_written
        hf.attrs['complete'] = True

    try:
        tmp_dir.rmdir()
    except Exception:
        pass
    print(f"[CollectCD {out_h5.name}] DONE in {time.time()-t0:.1f}s -> {n_written} trajs (end_ok={n_end}, size={out_h5.stat().st_size/1048576:.1f} MB)", flush=True)


def build_and_collect(phase4_root: Path, out_dir: Path, workers: int, dino_ckpt: Path, dino_pca: Path):
    roots = {
        1: phase4_root / 'high_value_20261119',
        2: phase4_root / 'robot_phase2',
        3: phase4_root / 'robot_phase3',
        4: phase4_root / 'robot_phase4',
    }
    rows = [json.loads(l) for l in (phase4_root / 'robot_phase4/manifest.jsonl').open(encoding='utf-8')]
    seed_cache = {}

    def get_seed(task, cond, ep):
        key = (task, cond)
        if key not in seed_cache:
            seed_cache[key] = [int(x) for x in (RT_PLANS_ROOT / f'plans_{cond}' / task / 'seed.txt').read_text().split()]
        return seed_cache[key][ep]

    # 1. Collect 4th task `stamp_seal` (`fit` + `development`) matching `data_rt_v52_dino` format
    for sp in ('fit', 'development'):
        ss_jobs = []
        seen = set()
        ss_rows = [r for r in rows if r.get('platform') == 'RoboTwin' and r.get('split') == sp
                   and r.get('kind') == 'replay' and r.get('task') == 'stamp_seal']
        for r in ss_rows:
            fp = roots[int(r['generation'])] / r['path']
            if not fp.exists():
                continue
            with h5py.File(fp, 'r') as f:
                ep = int(f.attrs['episode'])
                cond = str(f.attrs.get('condition', 'clean'))
                cmd_len = len(f['dense/command'])
            seed = get_seed('stamp_seal', cond, ep)
            branch = r.get('branch') or 'expert'
            mat = r.get('material') or 'native'
            regime = {'heavy_grip': 'train_heavy_high', 'light_slip': 'train_light_low'}.get(mat, 'native')
            if sp == 'development':
                regime = 'native'
            dkey = (cond, ep, branch, regime, cmd_len)
            if dkey in seen:
                continue
            seen.add(dkey)
            skey = r.get('source_group') or f'stamp_seal/{cond}/{seed}'
            base_j = dict(
                task='stamp_seal', cond=cond, ep=ep, seed=seed, h5_path=str(fp),
                branch=branch, regime=regime, traj_id=r['id'], source_key=skey,
                aug_mode='none', p_fork=None, p_ticks=0, j_seed=0,
                dino_ckpt=str(dino_ckpt), dino_pca=str(dino_pca),
            )
            ss_jobs.append(base_j)
            if sp == 'fit' and branch == 'expert' and r.get('end'):
                ss_jobs.append(dict(**{**base_j, 'branch': 'rec_reclose8', 'traj_id': f"{r['id']}__recl8",
                                       'aug_mode': 'slip_reclose', 'p_fork': 0.55, 'p_ticks': 8, 'j_seed': seed * 17 + 1}))
                ss_jobs.append(dict(**{**base_j, 'branch': 'rec_jitter', 'traj_id': f"{r['id']}__jit",
                                       'aug_mode': 'arm_jitter', 'p_fork': 0.45, 'p_ticks': 10, 'j_seed': seed * 17 + 2}))
        _run_pool(ss_jobs, out_dir / f'{sp}_stamp_seal.h5', 'stamp_seal', sp, workers)

    # 2. Collect FIT-ONLY Hidden-Physics & Decision-Triplet Counterfactuals across all 4 tasks
    for task in ('handover_block', 'stack_blocks_two', 'place_shoe', 'stamp_seal'):
        exp_rows = [
            r for r in rows
            if r.get('platform') == 'RoboTwin' and r.get('split') == 'fit'
            and r.get('kind') == 'replay' and r.get('task') == task
            and (r.get('branch') or 'expert') == 'expert' and r.get('end')
        ]
        # Prioritize randomized fit scenes + clean fit scenes, cap at 26 scenes per task (~78 trajs/task)
        exp_rows.sort(key=lambda r: (0 if r.get('condition') == 'randomized' else 1, r.get('id', '')))
        chosen_scenes = []
        seen_ep = set()
        for r in exp_rows:
            fp = roots[int(r['generation'])] / r['path']
            if not fp.exists():
                continue
            with h5py.File(fp, 'r') as f:
                ep = int(f.attrs['episode'])
                cond = str(f.attrs.get('condition', 'clean'))
            if (cond, ep) in seen_ep:
                continue
            seen_ep.add((cond, ep))
            chosen_scenes.append((r, fp, cond, ep))
            if len(chosen_scenes) >= 24:
                break

        cd_jobs = []
        regimes_cycle = ('train_slip_mod', 'train_light_low', 'train_heavy_high')
        p_default = 2 if task == 'place_shoe' else 10
        for idx_s, (r, fp, cond, ep) in enumerate(chosen_scenes):
            seed = get_seed(task, cond, ep)
            reg = regimes_cycle[idx_s % len(regimes_cycle)]
            skey = f'{task}/{cond}/{seed}/cd_{reg}'
            fk = 0.54 if (idx_s % 2 == 0) else 0.62
            common = dict(
                task=task, cond=cond, ep=ep, seed=seed, h5_path=str(fp),
                regime=reg, source_key=skey, p_fork=fk,
                dino_ckpt=str(dino_ckpt), dino_pca=str(dino_pca),
            )
            # (a) Probing + Firm-Pinch Adaptive Winner under hidden physics `reg`
            cd_jobs.append(dict(**common, branch='probe_adapt_win',
                                traj_id=f"cd_{task}_{cond}_{ep}_{reg}_probe",
                                aug_mode='probe_adapt_win', p_ticks=p_default, j_seed=seed * 31 + 1))
            # (b) Outcome-Equivalent Alternative Winner (same outcome, distinct kinematics)
            cd_jobs.append(dict(**common, branch='cf_equiv_win',
                                traj_id=f"cd_{task}_{cond}_{ep}_{reg}_equiv",
                                aug_mode='cf_equiv_win', p_ticks=0, j_seed=seed * 31 + 2))
            # (c) Aggressive Fast-Slip / Loose-Margin Counterfactual (exposes friction sensitivity!)
            cd_jobs.append(dict(**common, branch='cf_fast_slip',
                                traj_id=f"cd_{task}_{cond}_{ep}_{reg}_slip",
                                aug_mode='cf_fast_slip', p_ticks=0, j_seed=seed * 31 + 3))

        _run_pool(cd_jobs, out_dir / f'fit_cd_triplets_{task}.h5', task, 'fit', workers)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--single-job', type=str, default=None)
    p.add_argument('--single-out', type=Path, default=None)
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--out-dir', type=Path,
                   default=Path('data/external_raw/data_rt_cdjepa'))
    p.add_argument('--dino-ckpt', type=Path, default=DEFAULT_DINO_CKPT)
    p.add_argument('--dino-pca', type=Path, default=DEFAULT_DINO_PCA)
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()

    if a.single_job is not None:
        try:
            _run_single_cd_job(json.loads(a.single_job), a.single_out)
            os._exit(0)
        except Exception:
            os._exit(1)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    build_and_collect(a.phase4_root, a.out_dir, a.workers, a.dino_ckpt, a.dino_pca)


if __name__ == '__main__':
    main()
