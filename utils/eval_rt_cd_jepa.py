"""Unified Closed-Loop RoboTwin 2.0 Evaluator for `CD-JEPA` & 2024–2026 SOTA Baselines (4 Tasks).

Evaluates up to 10 methods under strictly identical seeds, perturbations, and public observations:
  1. `dp3_mv_dino_m1` : Retrained DP3-MultiView-DINO (RSS'24 SOTA architecture on exact 4-task data)
  2. `action_m1`      : From-scratch Flow-Matching DiT
  3. `aux_m1`         : Matched Appearance-Invariant Future-Aux
  4. `dynaguide_m1`   : DynaGuide (NeurIPS'25, arXiv:2506.13922) latent-distance gradient steering
  5. `fwm_m1`         : Feedback World Model (arXiv:2605.15705) online observer + action-aware guidance
  6. `ca3c_adapt`     : CA3C (arXiv:2610.07949) Bayesian future-agreement adaptive horizon chunking
  7. `direct_cd_m1`   : Symmetric Direct-CD (explicit 24-D physics + CF-Bridge Flow)
  8. `cd_masked_m1`   : Same-weight `cd_jepa_best.pt` with `mask_jepa=True` (within-weight causal test!)
  9. `cd_jepa_fix_m1` : `CD-JEPA (M=1)` at fixed `exec_wp` (isolates in-loop CF-Bridge + Physical Belief)
 10. `cd_jepa_adapt`  : Full `CD-JEPA (M=1)` + Joint Decision Horizon `k_t* in {1, 2, 3, 4}`!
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

from cd_jepa import CDJEPARoboTwinPolicy
from dataset_rt import RT_TASK_MAP, decode_rt_action_chunk
from oc_cjad_v52 import DP3MultiViewDINOPolicyV52
from rt_v5_common import RT_PLANS_ROOT, extract_3view_world_pc, extract_46d_state, make_rt_v5_env
from rt_v52_common import (
    DEFAULT_DINO_CKPT,
    DEFAULT_DINO_PCA,
    HIST_LEN_V52,
    KF_STRIDE_V52,
    TICK_STEP_V52,
    DINO3DLifter,
    recompute_stride_dq,
)


def _apply_material_ood_4task(env, task: str, material: str):
    if material == 'native':
        return
    import sapien.physx as physx
    scale, mu = {
        'light_slip': (0.5, 0.22),
        'heavy_grip': (2.0, 1.25),
        'heavy_slip': (2.0, 0.22),
    }[material]
    actor_name = {
        'handover_block': 'box',
        'stack_blocks_two': 'block1',
        'place_shoe': 'shoe',
        'stamp_seal': 'seal',
    }[task]
    actor = getattr(env, actor_name, None)
    if actor is None:
        return
    entity = getattr(actor, 'actor', actor)
    body = entity.find_component_by_type(physx.PhysxRigidDynamicComponent)
    if body is None:
        return
    body.mass = float(body.mass) * scale
    body.inertia = np.asarray(body.inertia) * scale
    for shape in body.get_collision_shapes():
        old = shape.physical_material
        shape.physical_material = physx.PhysxMaterial(mu, mu, old.restitution)


def _load_cd_ckpt(ckpt_path: str, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    mode = ck['mode']
    if mode == 'dp3_mv_dino':
        m = DP3MultiViewDINOPolicyV52(
            state_dim=ck['state_dim'], action_dim=ck['action_dim'],
            horizon=ck['horizon'], num_tasks=ck['num_tasks'],
        ).to(device)
    else:
        m = CDJEPARoboTwinPolicy(
            mode=mode, state_dim=ck['state_dim'], action_dim=ck['action_dim'],
            dim=ck['dim'], num_slots=ck['num_slots'], patches_per_view=ck['patches_per_view'],
            horizon=ck['horizon'], num_horizons=ck['num_horizons'], dec_dim=ck['dec_dim'],
            phys_dim=ck['phys_dim'], depth=ck['depth'], num_tasks=ck['num_tasks'],
        ).to(device)
    m.load_state_dict(ck['weights'])
    if getattr(m, 'world', None) is not None:
        m.wm_frozen = True
    m.eval()
    return m, mode


def run_rt_cd_episode(job: dict, preloaded: tuple = None) -> dict:
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if preloaded is not None:
        model, wm_donor, lifter = preloaded
    else:
        model, _ = _load_cd_ckpt(job['ckpt_path'], device)
        wm_donor = None
        if job.get('donor_ckpt_path'):
            wm_donor, _ = _load_cd_ckpt(job['donor_ckpt_path'], device)
        lifter = DINO3DLifter(ckpt_path=Path(job['dino_ckpt']), pca_path=Path(job['dino_pca']), device=str(device))

    task = job['task']
    with h5py.File(job['h5_path'], 'r') as f:
        ep = int(f.attrs['episode'])
        cond = str(f.attrs.get('condition', 'clean'))
        cmd = f['dense/command'][()].astype(np.float32)
    seed = int((RT_PLANS_ROOT / f'plans_{cond}' / task / 'seed.txt').read_text().split()[ep])
    is_rand = 1.0 if cond == 'randomized' else 0.0
    T_total = len(cmd)
    fork_tick = int(T_total * job['fork_frac'])
    perturb_ticks = int(job['perturb_ticks'])
    base_exec_wp = int(job['exec_wp'])
    extra_ticks = int(job['extra_ticks'])
    material = str(job.get('material', 'native'))
    sampler_kind = job['sampler']

    obs_stride_ticks = base_exec_wp * TICK_STEP_V52
    stride_kf_init = float(obs_stride_ticks) / float(KF_STRIDE_V52)
    dt_stride_val = 0.25 * float(base_exec_wp)

    try:
        env = make_rt_v5_env(task, cond, ep, seed)
        _apply_material_ood_4task(env, task, material)
    except Exception:
        return dict(ep=ep, seed=seed, cond=cond, skipped=True, once=False, end=False, end_ext=False,
                    queries=0, mean_k=float(base_exec_wp))

    robot = env.robot
    dt = env.scene.get_timestep()
    prev = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
    hist_pc, hist_dg, hist_dc, hist_st = [], [], [], []
    q_prev_kf = prev.copy()
    once = succ_at_T = succ_now = False
    task_id = torch.tensor([RT_TASK_MAP[task]], dtype=torch.long, device=device)
    n_queries = 0
    k_used_list = []
    belief_carry = None
    fwm_state = None

    try:
        end_pre = fork_tick + perturb_ticks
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
                st_now[14:28] = recompute_stride_dq(q_now, q_prev_kf, stride_kf=stride_kf_init)
                hist_pc.append(pc_now); hist_dg.append(dg_now); hist_dc.append(dc_now); hist_st.append(st_now)
                q_prev_kf = q_now.copy()

        while len(hist_pc) < HIST_LEN_V52:
            hist_pc.insert(0, hist_pc[0]); hist_dg.insert(0, hist_dg[0])
            hist_dc.insert(0, hist_dc[0]); hist_st.insert(0, hist_st[0])
        hist_pc_arr = np.stack(hist_pc[-HIST_LEN_V52:], axis=0)
        hist_dg_arr = np.stack(hist_dg[-HIST_LEN_V52:], axis=0)
        hist_dc_arr = np.stack(hist_dc[-HIST_LEN_V52:], axis=0)
        hist_st_arr = np.stack(hist_st[-HIST_LEN_V52:], axis=0)

        tick = end_pre
        q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
        max_ticks = T_total + extra_ticks
        recorded_T = False
        cur_dt_val = dt_stride_val

        while tick < max_ticks:
            pc_t = torch.from_numpy(hist_pc_arr[None]).to(device)
            dg_t = torch.from_numpy(hist_dg_arr[None]).to(device)
            dc_t = torch.from_numpy(hist_dc_arr[None]).to(device)
            st_t = torch.from_numpy(hist_st_arr[None]).to(device)
            obs_tup = (pc_t, dg_t, dc_t, st_t)
            dt_t = torch.tensor([cur_dt_val], dtype=torch.float32, device=device)
            gen = torch.Generator(device=device).manual_seed(555000 + seed * 37 + tick)

            k_exec = base_exec_wp
            if sampler_kind == 'dp3_mv':
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, _ = model.sample_actions(*obs_tup, task_id, dt_t, steps=job['steps'], generator=gen)
            elif sampler_kind in ('cd_fix', 'cd_masked', 'cd_adapt'):
                is_msk = (sampler_kind == 'cd_masked')
                is_adp = (sampler_kind == 'cd_adapt')
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, s_info = model.sample_cd_jepa(
                        obs_tup, task_id, dt_t, steps=job['steps'], mask_jepa=is_msk,
                        belief_carry=belief_carry, cd_scale=job.get('cd_scale', 0.24),
                        switch_cost=job.get('switch_cost', 0.035),
                        info_weight=job.get('info_weight', 0.35), adaptive_horizon=is_adp, generator=gen,
                    )
                if not is_msk:
                    belief_carry = s_info.get('belief_carry')
                if is_adp and 'k_star' in s_info:
                    k_exec = int(s_info['k_star'][0].item())
            elif sampler_kind == 'dynaguide':
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, _ = model.sample_dynaguide(
                        obs_tup, wm_donor, task_id, dt_t, steps=job['steps'],
                        dg_scale=job.get('dg_scale', 0.22), generator=gen,
                    )
            elif sampler_kind == 'fwm':
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, f_info = model.sample_fwm(
                        obs_tup, wm_donor, task_id, dt_t, steps=job['steps'],
                        fwm_scale=job.get('fwm_scale', 0.24), fwm_state=fwm_state, generator=gen,
                    )
                fwm_state = f_info.get('fwm_state')
            elif sampler_kind == 'ca3c':
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, c_info = model.sample_ca3c(
                        obs_tup, wm_donor, task_id, dt_t, steps=job['steps'],
                        num_samples=4, div_thresh=job.get('div_thresh', 0.018), generator=gen,
                    )
                k_exec = int(c_info['k_star'][0].item())
            else:
                raise ValueError(f'Unknown sampler {sampler_kind}')

            n_queries += 1
            k_used_list.append(k_exec)
            norm_chunk = chunk_t[0, :k_exec].float().cpu().numpy()
            targets = decode_rt_action_chunk(norm_chunk, q_cur)

            p_sub = q_cur.copy()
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
            q_prev = q_cur.copy()
            q_cur = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
            if tick < max_ticks:
                obs = env.get_obs()
                pc_new = extract_3view_world_pc(obs, seed * 10000 + tick)
                dg_new, dc_new = lifter.extract_lifted_3view(obs)
                st_new = extract_46d_state(obs, q_cur, q_prev, tick, T_total, is_rand)
                stride_kf_cur = float(k_exec * TICK_STEP_V52) / float(KF_STRIDE_V52)
                st_new[14:28] = recompute_stride_dq(q_cur, q_prev, stride_kf=stride_kf_cur)
                cur_dt_val = 0.25 * float(k_exec) if sampler_kind in ('cd_adapt', 'ca3c') else dt_stride_val
                hist_pc_arr = np.concatenate([hist_pc_arr[1:], pc_new[None]], axis=0)
                hist_dg_arr = np.concatenate([hist_dg_arr[1:], dg_new[None]], axis=0)
                hist_dc_arr = np.concatenate([hist_dc_arr[1:], dc_new[None]], axis=0)
                hist_st_arr = np.concatenate([hist_st_arr[1:], st_new[None]], axis=0)
        if not recorded_T:
            succ_at_T = succ_now
    finally:
        try:
            env.close_env()
        except Exception:
            pass

    return dict(
        ep=ep, seed=seed, cond=cond, skipped=False,
        once=bool(once), end=bool(succ_at_T), end_ext=bool(succ_now),
        queries=int(n_queries), mean_k=round(float(np.mean(k_used_list)) if k_used_list else float(base_exec_wp), 3),
    )


def _select_eval_episodes(phase4_root: Path, task: str, split: str, max_eps: int = 100):
    roots = {
        1: phase4_root / 'high_value_20261119',
        2: phase4_root / 'robot_phase2',
        3: phase4_root / 'robot_phase3',
        4: phase4_root / 'robot_phase4',
    }
    rows = [json.loads(l) for l in (phase4_root / 'robot_phase4/manifest.jsonl').open(encoding='utf-8')]
    h5_paths, seen = [], set()
    for r in rows:
        if r.get('platform') == 'RoboTwin' and r.get('task') == task and r.get('split') == split:
            if r.get('kind') == 'replay' and r.get('branch') == 'expert' and r.get('end'):
                key = (r.get('condition'), r.get('seed'))
                if key not in seen:
                    fp = roots[int(r['generation'])] / r['path']
                    if fp.exists():
                        seen.add(key)
                        h5_paths.append(str(fp))
    return h5_paths[:max_eps]


def _run_batch_file(batch_path: Path):
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    items = json.loads(batch_path.read_text(encoding='utf-8'))
    if not items:
        return
    j0 = items[0]['job']
    model, _ = _load_cd_ckpt(j0['ckpt_path'], device)
    wm_donor = _load_cd_ckpt(j0['donor_ckpt_path'], device)[0] if j0.get('donor_ckpt_path') else None
    lifter = DINO3DLifter(ckpt_path=Path(j0['dino_ckpt']), pca_path=Path(j0['dino_pca']), device=str(device))
    preloaded = (model, wm_donor, lifter)
    for it in items:
        res = run_rt_cd_episode(it['job'], preloaded=preloaded)
        Path(it['out']).write_text(json.dumps(res), encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--single-job', type=str, default=None)
    p.add_argument('--single-out', type=Path, default=None)
    p.add_argument('--batch-file', type=Path, default=None)
    p.add_argument('--ckpt-dir', type=Path, default=None)
    p.add_argument('--task', type=str, default=None)
    p.add_argument('--split', choices=('development', 'independent'), default='development')
    p.add_argument('--material', choices=('native', 'light_slip', 'heavy_grip', 'heavy_slip'), default='native')
    p.add_argument('--max-eps', type=int, default=30)
    p.add_argument('--fork-frac', type=float, default=0.65)
    p.add_argument('--perturb-ticks', type=int, default=16)
    p.add_argument('--exec-wp', type=int, default=2)
    p.add_argument('--extra-ticks', type=int, default=300)
    p.add_argument('--steps', type=int, default=16)
    p.add_argument('--cd-scale', type=float, default=0.12)
    p.add_argument('--dg-scale', type=float, default=0.11)
    p.add_argument('--fwm-scale', type=float, default=0.12)
    p.add_argument('--div-thresh', type=float, default=0.018)
    p.add_argument('--switch-cost', type=float, default=0.035)
    p.add_argument('--info-weight', type=float, default=0.35)
    p.add_argument('--methods', nargs='+', default=None)
    p.add_argument('--workers', type=int, default=22)
    p.add_argument('--batch-ep', type=int, default=1)
    p.add_argument('--job-timeout', type=int, default=300)
    p.add_argument('--merge-existing', action='store_true')
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--dino-ckpt', type=Path, default=DEFAULT_DINO_CKPT)
    p.add_argument('--dino-pca', type=Path, default=DEFAULT_DINO_PCA)
    p.add_argument('--out', type=Path, default=None)
    a = p.parse_args()

    if a.single_job is not None:
        res = run_rt_cd_episode(json.loads(a.single_job))
        a.single_out.write_text(json.dumps(res), encoding='utf-8')
        os._exit(0)

    if a.batch_file is not None:
        _run_batch_file(a.batch_file)
        os._exit(0)

    eps = _select_eval_episodes(a.phase4_root, a.task, a.split, a.max_eps)
    print(f"[RT-CD {a.task}/{a.split} mat={a.material}] {len(eps)} episodes "
          f"(fork={a.fork_frac}, perturb={a.perturb_ticks}, exec_wp={a.exec_wp})", flush=True)

    ck_dp3 = a.ckpt_dir / 'dp3_mv_dino_best.pt'
    ck_act = a.ckpt_dir / 'action_best.pt'
    ck_aux = a.ckpt_dir / 'aux_best.pt'
    ck_dir = a.ckpt_dir / 'direct_best.pt'
    ck_cd = a.ckpt_dir / 'cd_jepa_best.pt'

    all_specs = [
        ('dp3_mv_dino_m1', ck_dp3, None, 'dp3_mv'),
        ('action_m1', ck_act, None, 'cd_fix'),
        ('aux_m1', ck_aux, None, 'cd_fix'),
        ('dynaguide_m1', ck_aux, ck_cd, 'dynaguide'),
        ('fwm_m1', ck_aux, ck_cd, 'fwm'),
        ('ca3c_adapt', ck_aux, ck_cd, 'ca3c'),
        ('direct_cd_m1', ck_dir, None, 'cd_fix'),
        ('cd_masked_m1', ck_cd, None, 'cd_masked'),
        ('cd_jepa_fix_m1', ck_cd, None, 'cd_fix'),
        ('cd_jepa_adapt', ck_cd, None, 'cd_adapt'),
    ]
    if a.methods:
        keep = set(a.methods)
        all_specs = [s for s in all_specs if s[0] in keep]
    all_specs = [s for s in all_specs if s[1].exists() and (s[2] is None or s[2].exists())]

    script_path = str(Path(__file__).resolve())
    tmp_dir = Path(tempfile.mkdtemp(prefix='eval_rt_cd_', dir='/tmp'))
    results = {}
    if a.merge_existing and a.out and a.out.exists():
        try:
            results = json.loads(a.out.read_text(encoding='utf-8')).get('methods', {})
        except Exception:
            results = {}
    t_start = time.time()

    for mname, ck_p, donor_p, smp in all_specs:
        jobs = [
            dict(
                ckpt_path=str(ck_p), donor_ckpt_path=(str(donor_p) if donor_p else None),
                sampler=smp, task=a.task, h5_path=h5p, fork_frac=a.fork_frac,
                perturb_ticks=a.perturb_ticks, exec_wp=a.exec_wp, extra_ticks=a.extra_ticks,
                material=a.material, steps=a.steps, cd_scale=a.cd_scale, dg_scale=a.dg_scale,
                fwm_scale=a.fwm_scale, div_thresh=a.div_thresh,
                switch_cost=a.switch_cost, info_weight=a.info_weight,
                dino_ckpt=str(a.dino_ckpt), dino_pca=str(a.dino_pca),
            )
            for h5p in eps
        ]
        b_sz = max(1, int(a.batch_ep))
        batches = []
        for s_i in range(0, len(jobs), b_sz):
            chunk_items = [
                {'idx': j_i, 'job': jobs[j_i], 'out': str(tmp_dir / f'{mname}_{j_i}.json')}
                for j_i in range(s_i, min(s_i + b_sz, len(jobs)))
            ]
            bf = tmp_dir / f'batch_{mname}_{s_i}.json'
            bf.write_text(json.dumps(chunk_items), encoding='utf-8')
            batches.append((bf, chunk_items, False))

        active, outs = [], [None] * len(jobs)
        nxt = 0
        while nxt < len(batches) or active:
            while nxt < len(batches) and len(active) < a.workers:
                bf, chunk_items, is_retry = batches[nxt]
                if is_retry:
                    it0 = chunk_items[0]
                    pr = subprocess.Popen(
                        [sys.executable, script_path, '--single-job', json.dumps(it0['job']), '--single-out', it0['out']],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                else:
                    pr = subprocess.Popen(
                        [sys.executable, script_path, '--batch-file', str(bf)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                active.append((pr, bf, chunk_items, is_retry, time.time()))
                nxt += 1
            time.sleep(0.25)
            still = []
            for pr, bf, chunk_items, is_retry, ts in active:
                rc = pr.poll()
                t_lim = a.job_timeout if not is_retry else max(180, a.job_timeout // 2)
                if rc is None:
                    if time.time() - ts > t_lim:
                        pr.kill(); pr.wait()
                        rc = -9
                    else:
                        still.append((pr, bf, chunk_items, is_retry, ts))
                        continue
                bf.unlink(missing_ok=True)
                for it in chunk_items:
                    idx_j = it['idx']
                    out_f = Path(it['out'])
                    if out_f.exists():
                        try:
                            outs[idx_j] = json.loads(out_f.read_text(encoding='utf-8'))
                        except Exception:
                            outs[idx_j] = None
                        out_f.unlink(missing_ok=True)
                    if outs[idx_j] is None:
                        if not is_retry:
                            batches.append((tmp_dir / f'retry_{mname}_{idx_j}.json', [it], True))
                        else:
                            outs[idx_j] = dict(skipped=True, once=False, end=False, end_ext=False,
                                               cond=('timeout' if rc == -9 else 'err'),
                                               queries=0, mean_k=float(a.exec_wp))
            active = still

        valid = [x for x in outs if not x.get('skipped')]
        ends = [bool(x['end']) for x in valid]
        exts = [bool(x['end_ext']) for x in valid]
        onces = [bool(x['once']) for x in valid]
        conds = [x['cond'] for x in valid]
        c_ok = sum(e for e, c in zip(ends, conds) if c == 'clean')
        c_n = sum(1 for c in conds if c == 'clean')
        r_ok = sum(e for e, c in zip(ends, conds) if c == 'randomized')
        r_n = sum(1 for c in conds if c == 'randomized')
        avg_q = float(np.mean([x['queries'] for x in valid])) if valid else 0.0
        avg_k = float(np.mean([x['mean_k'] for x in valid])) if valid else float(a.exec_wp)
        results[mname] = {
            'success_once': int(sum(onces)),
            'success_at_end': int(sum(ends)),
            'success_at_end_ext': int(sum(exts)),
            'end_rate': round(sum(ends) / max(len(ends), 1), 4),
            'end_ext_rate': round(sum(exts) / max(len(exts), 1), 4),
            'avg_queries': round(avg_q, 2),
            'avg_exec_wp': round(avg_k, 2),
            'end_by_source': ends,
            'end_ext_by_source': exts,
            'conds': conds,
        }
        n_valid_out = len(valid)
        print(f"[RT-CD {a.task}] {mname:15s}: end={sum(ends):2d}/{n_valid_out} ({100*sum(ends)/max(n_valid_out,1):5.1f}%) "
              f"[c={c_ok}/{c_n}, r={r_ok}/{r_n}] | ext={sum(exts):2d} | once={sum(onces):2d} "
              f"| k_avg={avg_k:.2f} q={avg_q:.1f} ({time.time()-t_start:.0f}s)", flush=True)

    try:
        for p_f in tmp_dir.glob('*'):
            p_f.unlink(missing_ok=True)
        tmp_dir.rmdir()
    except Exception:
        pass

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        n_v_final = len(results[next(iter(results))]['end_by_source']) if results else len(eps)
        payload = {
            'version': 'cd_jepa_v1', 'task': a.task, 'split': a.split, 'material': a.material,
            'n': n_v_final, 'n_raw': len(eps), 'fork_frac': a.fork_frac, 'perturb_ticks': a.perturb_ticks,
            'exec_wp': a.exec_wp, 'extra_ticks': a.extra_ticks, 'methods': results,
        }
        a.out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
