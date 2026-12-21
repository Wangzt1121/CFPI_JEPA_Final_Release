"""100% Crash-Proof Subprocess-Isolated 3-View World-Frame RoboTwin 2.0 Collector for OC-CJAD v5.

Each rollout executes in its own isolated OS subprocess (`--single-job`) with a hard timeout (180s),
immediately freeing 100% of SAPIEN Vulkan / GPU resources after each episode. This completely eliminates
SAPIEN Vulkan memory leaks and ProcessPoolExecutor deadlocks on `randomized` cluttered scenes!
Writes every completed trajectory immediately to HDF5 with full per-`traj_id` resume support.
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
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

from dataset_rt import ARM_IDXS, GRIP_IDXS, encode_rt_action_chunk
from rt_v5_common import (HORIZON_V5, KF_STRIDE_V5, RT_PLANS_ROOT,
                          TICK_STEP_V5, extract_24d_phys, extract_3view_world_pc,
                          extract_46d_state, make_rt_v5_env)


def _step_robot(env, robot, dt, tgt, prev):
    vel = np.clip((tgt - prev) / dt, -3.0, 3.0)
    for side, st in (('left', 0), ('right', 7)):
        robot.set_arm_joints(tgt[st:st + 6], vel[st:st + 6], side)
        robot.set_gripper(float(np.clip(tgt[st + 6], 0.0, 1.0)), side, 1.0)
    env.scene.step()
    return tgt


def _build_augmented_cmd(cmd: np.ndarray, aug_mode: str, fork_frac, perturb_ticks: int, jitter_seed: int):
    T = len(cmd)
    if aug_mode == 'none' or fork_frac is None:
        return cmd, 0
    rng = np.random.default_rng(jitter_seed)
    fk = int(np.clip(T * fork_frac, 30, T - 45))

    if aug_mode == 'arm_jitter':
        kick = rng.normal(0.0, 0.055, size=(1, len(ARM_IDXS))).astype(np.float32)
        hold_n = max(int(perturb_ticks), 10)
        p = cmd[:fk].copy()
        j_seq = cmd[fk:min(fk + hold_n, T)].copy()
        j_seq[:, ARM_IDXS] += kick
        b_start = min(fk + hold_n, T - 1)
        b_len = min(35, T - b_start)
        b_seq = cmd[b_start:b_start + b_len].copy()
        if len(b_seq) > 0:
            alphas = np.linspace(1.0, 0.0, len(b_seq), dtype=np.float32)[:, None]
            b_seq[:, ARM_IDXS] += alphas * kick
        tail = cmd[b_start + b_len:]
        return np.concatenate([p, j_seq, b_seq, tail], axis=0), fk + hold_n

    elif aug_mode == 'slip_reclose':
        p_n = max(int(perturb_ticks), 4)
        kick = rng.normal(0.0, 0.030, size=(1, len(ARM_IDXS))).astype(np.float32)
        p = cmd[:fk].copy()
        s_seq = np.repeat(cmd[fk:fk + 1], p_n, axis=0)
        s_seq[:, GRIP_IDXS] = 1.0
        s_seq[:, ARM_IDXS] += kick
        b_len = 28
        alphas = np.linspace(0.0, 1.0, b_len, dtype=np.float32)[:, None]
        b_seq = (1.0 - alphas) * s_seq[-1:] + alphas * cmd[fk:fk + 1]
        b_seq[:, GRIP_IDXS] = cmd[fk, GRIP_IDXS]
        return np.concatenate([p, s_seq, b_seq, cmd[fk:]], axis=0), fk + p_n

    elif aug_mode == 'rewind_slip':
        p_n = max(int(perturb_ticks), 8)
        rew = max(fk - 60, 0)
        kick = rng.normal(0.0, 0.025, size=(1, len(ARM_IDXS))).astype(np.float32)
        p = cmd[:fk].copy()
        s_seq = np.repeat(cmd[fk:fk + 1], p_n, axis=0)
        s_seq[:, GRIP_IDXS] = 1.0
        s_seq[:, ARM_IDXS] += kick
        b_len = 45
        alphas = np.linspace(0.0, 1.0, b_len, dtype=np.float32)[:, None]
        b_seq = (1.0 - alphas) * s_seq[-1:] + alphas * cmd[rew:rew + 1]
        b_seq[:, GRIP_IDXS] = 1.0
        return np.concatenate([p, s_seq, b_seq, cmd[rew:]], axis=0), fk + p_n

    return cmd, 0


def _run_single_job(job: dict, out_npz: Path):
    """Execute one rollout inside an isolated subprocess and save compact .npz."""
    with h5py.File(job['h5_path'], 'r') as f:
        cmd = f['dense/command'][()].astype(np.float32)

    env = make_rt_v5_env(job['task'], job['cond'], job['ep'], job['seed'])
    robot = env.robot
    dt = env.scene.get_timestep()
    is_rand = 1.0 if job['cond'] == 'randomized' else 0.0
    full_cmd, rec_start_tick = _build_augmented_cmd(
        cmd, job['aug_mode'], job['p_fork'], job['p_ticks'], job['j_seed']
    )
    T_tot = len(full_cmd)
    prev = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
    q_prev_kf = prev.copy()

    pcs, states, phys_list, chunks, ticks_rec = [], [], [], [], []
    once = False
    try:
        for tick in range(T_tot):
            if tick % KF_STRIDE_V5 == 0 or tick == T_tot - 1:
                q_now = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
                obs = env.get_obs()
                pc = extract_3view_world_pc(obs, job['seed'] * 10000 + tick + (1 if job['aug_mode'] != 'none' else 0))
                st = extract_46d_state(obs, q_now, q_prev_kf, tick, T_tot, is_rand)
                ph = extract_24d_phys(env, obs, stage_val=float(tick) / max(T_tot - 1, 1))
                t_idx = np.clip(tick + np.arange(1, HORIZON_V5 + 1) * TICK_STEP_V5, 0, T_tot - 1)
                chk = encode_rt_action_chunk(full_cmd[t_idx], q_now)
                pcs.append(pc.astype(np.float16))
                states.append(st)
                phys_list.append(ph)
                chunks.append(chk)
                ticks_rec.append(tick)
                once |= bool(env.check_success())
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
        state=np.stack(states, axis=0),
        phys=np.stack(phys_list, axis=0),
        chunks=np.stack(chunks, axis=0),
        ticks=np.asarray(ticks_rec, dtype=np.int32),
        rec_start_tick=np.int32(rec_start_tick),
        end_success=np.bool_(end_succ),
        once_success=np.bool_(once),
        is_recovery_aug=np.bool_(job['aug_mode'] != 'none'),
    )


def _append_npz_to_h5(hf, group_idx: int, job: dict, npz_path: Path):
    d = np.load(npz_path)
    g = hf.create_group(f't_{group_idx:04d}')
    g.attrs['traj_id'] = job['traj_id']
    g.attrs['task'] = job['task']
    g.attrs['cond'] = job['cond']
    g.attrs['ep'] = job['ep']
    g.attrs['seed'] = job['seed']
    g.attrs['branch'] = job['branch']
    g.attrs['source_key'] = job['source_key']
    g.attrs['rec_start_tick'] = int(d['rec_start_tick'])
    g.attrs['end_success'] = bool(d['end_success'])
    g.attrs['once_success'] = bool(d['once_success'])
    g.attrs['is_recovery_aug'] = bool(d['is_recovery_aug'])
    g.create_dataset('pc', data=d['pc'], compression='lzf')
    g.create_dataset('state', data=d['state'], compression='lzf')
    g.create_dataset('phys', data=d['phys'], compression='lzf')
    g.create_dataset('chunks', data=d['chunks'], compression='lzf')
    g.create_dataset('ticks', data=d['ticks'])
    return bool(d['end_success']), bool(d['is_recovery_aug'])


def collect_split(phase4_root: Path, out_dir: Path, split: str, tasks, workers: int,
                  add_recovery_aug: bool = False, max_rec_per_task: int = 35, job_timeout: int = 180):
    roots = {
        1: phase4_root / 'high_value_20261119',
        2: phase4_root / 'robot_phase2',
        3: phase4_root / 'robot_phase3',
        4: phase4_root / 'robot_phase4',
    }
    rows = [json.loads(l) for l in (phase4_root / 'robot_phase4/manifest.jsonl').open(encoding='utf-8')]
    seed_cache = {}
    script_path = str(Path(__file__).resolve())

    def get_seed(task, cond, ep):
        key = (task, cond)
        if key not in seed_cache:
            seed_cache[key] = [int(x) for x in (RT_PLANS_ROOT / f'plans_{cond}' / task / 'seed.txt').read_text().split()]
        return seed_cache[key][ep]

    for task in tasks:
        out_h5 = out_dir / f'{split}_{task}.h5'
        done_ids = set()
        n_written, n_end, n_rec_ok, n_rec_tot = 0, 0, 0, 0
        if out_h5.exists():
            try:
                with h5py.File(out_h5, 'r') as hf:
                    if hf.attrs.get('complete', False):
                        print(f"[Collect {split}/{task}] Already complete ({hf.attrs.get('count', 0)} trajs), skipping.", flush=True)
                        continue
                    for gk in hf.keys():
                        g = hf[gk]
                        done_ids.add(str(g.attrs['traj_id']))
                        n_written += 1
                        n_end += int(bool(g.attrs['end_success']))
                        if bool(g.attrs['is_recovery_aug']):
                            n_rec_tot += 1
                            n_rec_ok += int(bool(g.attrs['end_success']))
                print(f"[Collect {split}/{task}] Resuming from {n_written} existing trajectories...", flush=True)
            except Exception:
                out_h5.unlink(missing_ok=True)
                done_ids.clear()
                n_written = n_end = n_rec_ok = n_rec_tot = 0

        jobs = []
        rec_added = 0
        seen_rec_src = set()
        seen_dedup = set()
        for r in rows:
            if r.get('platform') != 'RoboTwin' or r.get('split') != split or r.get('kind') != 'replay' or r.get('task') != task:
                continue
            fp = roots[int(r['generation'])] / r['path']
            if not fp.exists():
                continue
            with h5py.File(fp, 'r') as f:
                ep = int(f.attrs['episode'])
                cond = str(f.attrs.get('condition', 'clean'))
                cmd_len = len(f['dense/command'])
            seed = get_seed(task, cond, ep)
            skey = r.get('source_group') or f'{task}/{cond}/{seed}'
            branch = r.get('branch') or 'expert'
            if task == 'handover_block' and branch in ('repeat', 'close', 'close12', 'wrist'):
                continue
            if split == 'development' and branch not in ('expert', 'wait', 'late', 'open', 'premature_release', 'close8'):
                continue
            dkey = (cond, ep, branch, cmd_len)
            if dkey in seen_dedup:
                continue
            seen_dedup.add(dkey)
            jobs.append(dict(
                task=task, cond=cond, ep=ep, seed=seed, h5_path=str(fp),
                branch=branch, traj_id=r['id'], source_key=skey,
                aug_mode='none', p_fork=None, p_ticks=0, j_seed=0,
            ))
            if add_recovery_aug and branch == 'expert' and r.get('end') and skey not in seen_rec_src and rec_added < max_rec_per_task:
                seen_rec_src.add(skey)
                rec_added += 1
                if task == 'stack_blocks_two':
                    jobs.append(dict(task=task, cond=cond, ep=ep, seed=seed, h5_path=str(fp),
                                     branch='rec_rewind12', traj_id=f"{r['id']}__rew12", source_key=skey,
                                     aug_mode='rewind_slip', p_fork=0.60, p_ticks=12, j_seed=seed * 17 + 1))
                    jobs.append(dict(task=task, cond=cond, ep=ep, seed=seed, h5_path=str(fp),
                                     branch='rec_reclose8', traj_id=f"{r['id']}__recl8", source_key=skey,
                                     aug_mode='slip_reclose', p_fork=0.55, p_ticks=8, j_seed=seed * 17 + 2))
                elif task == 'handover_block':
                    jobs.append(dict(task=task, cond=cond, ep=ep, seed=seed, h5_path=str(fp),
                                     branch='rec_reclose10', traj_id=f"{r['id']}__recl10", source_key=skey,
                                     aug_mode='slip_reclose', p_fork=0.62, p_ticks=10, j_seed=seed * 17 + 1))
                    jobs.append(dict(task=task, cond=cond, ep=ep, seed=seed, h5_path=str(fp),
                                     branch='rec_jitter', traj_id=f"{r['id']}__jit", source_key=skey,
                                     aug_mode='arm_jitter', p_fork=0.48, p_ticks=12, j_seed=seed * 17 + 2))
                elif task == 'place_shoe':
                    jobs.append(dict(task=task, cond=cond, ep=ep, seed=seed, h5_path=str(fp),
                                     branch='rec_reclose6', traj_id=f"{r['id']}__recl6", source_key=skey,
                                     aug_mode='slip_reclose', p_fork=0.55, p_ticks=6, j_seed=seed * 17 + 1))
                    jobs.append(dict(task=task, cond=cond, ep=ep, seed=seed, h5_path=str(fp),
                                     branch='rec_jitter', traj_id=f"{r['id']}__jit", source_key=skey,
                                     aug_mode='arm_jitter', p_fork=0.42, p_ticks=12, j_seed=seed * 17 + 2))

        pending = [j for j in jobs if j['traj_id'] not in done_ids]
        t0 = time.time()
        print(f"[Collect {split}/{task}] Total={len(jobs)}, Pending={len(pending)} on {workers} isolated subprocess workers...", flush=True)

        tmp_dir = Path(tempfile.mkdtemp(prefix=f'rtv5_{split}_{task}_', dir='/tmp'))
        active = []   # list of (proc, job, npz_path, t_start)
        next_i = 0
        n_fail = 0
        done_since_log = 0

        mode_open = 'a' if out_h5.exists() else 'w'
        with h5py.File(out_h5, mode_open) as hf:
            hf.attrs['task'] = task
            hf.attrs['split'] = split
            hf.attrs['complete'] = False

            while next_i < len(pending) or active:
                # Launch up to `workers` concurrent isolated subprocesses
                while next_i < len(pending) and len(active) < workers:
                    j = pending[next_i]
                    npz_p = tmp_dir / f'j_{next_i:04d}.npz'
                    proc = subprocess.Popen(
                        [sys.executable, script_path, '--single-job', json.dumps(j), '--single-out', str(npz_p)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    active.append((proc, j, npz_p, time.time()))
                    next_i += 1

                time.sleep(0.4)
                still = []
                for proc, j, npz_p, ts in active:
                    rc = proc.poll()
                    if rc is None:
                        if time.time() - ts > job_timeout:
                            proc.kill()
                            proc.wait()
                            npz_p.unlink(missing_ok=True)
                            n_fail += 1
                            print(f"  [TIMEOUT] {j['traj_id']} ({j['cond']} ep={j['ep']})", flush=True)
                        else:
                            still.append((proc, j, npz_p, ts))
                    else:
                        if rc == 0 and npz_p.exists():
                            try:
                                es, is_r = _append_npz_to_h5(hf, n_written, j, npz_p)
                                n_written += 1
                                n_end += int(es)
                                if is_r:
                                    n_rec_tot += 1
                                    n_rec_ok += int(es)
                                done_since_log += 1
                                hf.flush()
                            except Exception as e:
                                n_fail += 1
                                print(f"  [WRITE_ERR] {j['traj_id']}: {e}", flush=True)
                            finally:
                                npz_p.unlink(missing_ok=True)
                        else:
                            n_fail += 1
                            npz_p.unlink(missing_ok=True)
                active = still

                if done_since_log >= 18:
                    done_since_log = 0
                    elapsed = time.time() - t0
                    rate = max(n_written - len(done_ids), 1) / max(elapsed, 1.0)
                    print(f"  [{split}/{task}] written={n_written}/{len(jobs)} (fail={n_fail}), "
                          f"end_ok={n_end}/{n_written}, rec_ok={n_rec_ok}/{n_rec_tot} "
                          f"({elapsed:.0f}s, {1.0/rate:.1f}s/traj)", flush=True)

            hf.attrs['count'] = n_written
            hf.attrs['complete'] = True

        try:
            tmp_dir.rmdir()
        except Exception:
            pass
        mb = out_h5.stat().st_size / 1048576.0
        print(f"[Collect {split}/{task}] DONE in {time.time()-t0:.1f}s -> {n_written}/{len(jobs)} trajs "
              f"(fail={n_fail}, end_ok={n_end}/{n_written}, rec_ok={n_rec_ok}/{n_rec_tot}, size={mb:.1f} MB)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--single-job', type=str, default=None)
    p.add_argument('--single-out', type=Path, default=None)
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--out-dir', type=Path, default=None)
    p.add_argument('--tasks', nargs='+', default=['handover_block', 'stack_blocks_two', 'place_shoe'])
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--max-rec-per-task', type=int, default=35)
    p.add_argument('--job-timeout', type=int, default=180)
    a = p.parse_args()

    if a.single_job is not None:
        try:
            _run_single_job(json.loads(a.single_job), a.single_out)
            os._exit(0)
        except Exception:
            os._exit(1)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    collect_split(a.phase4_root, a.out_dir, 'fit', a.tasks, a.workers,
                  add_recovery_aug=True, max_rec_per_task=a.max_rec_per_task, job_timeout=a.job_timeout)
    collect_split(a.phase4_root, a.out_dir, 'development', a.tasks, a.workers,
                  add_recovery_aug=False, job_timeout=a.job_timeout)


if __name__ == '__main__':
    main()
