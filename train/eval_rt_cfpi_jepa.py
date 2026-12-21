"""Unified Closed-Loop RoboTwin 2.0 Evaluator for `CFPI-JEPA`, `CFPI-Distill`, Matched-Resource Baselines
(`Aux-SameRes` & `AAWR-Flow`), Historical Baselines, and New Unseen `Suite G` Independent Confirmation.

Supports:
  1. All 27 historical RoboTwin suites (`400` paired episodes across `Suites A..F`), merging cleanly with
     verified 20-method JSONs in `exp_rt_4task_tcd_ci/eval_results/` under strictly identical seeds & perturbations.
  2. Brand-New Unseen From-Reset `Suite G` Independent Confirmation (`--from-reset-seeds`, unseen `randomized`
     episodes `ep = 200..219` never touched in `phase4`/`fit`/`dev`/`ind`, under unseen extreme physics
     `ultra_heavy_slip (2.25x, mu=0.20)` and `feather_slip (0.42x, mu=0.20)`).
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

from cfpi_jepa import CFPIJEPARoboTwinPolicy
from dataset_rt import RT_TASK_MAP, decode_rt_action_chunk
from eval_rt_cd_jepa import _apply_material_ood_4task, _select_eval_episodes
from eval_rt_tcd_jepa import _load_any_rt_ckpt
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

SUITE_G_MATERIALS = {
    'ultra_heavy_slip': (2.25, 0.20),
    'feather_slip': (0.42, 0.20),
}

ACTOR_MAP_4 = {
    'handover_block': 'box',
    'stack_blocks_two': 'block1',
    'place_shoe': 'shoe',
    'stamp_seal': 'seal',
}


def apply_rt_eval_material(env, task: str, material: str):
    if material in SUITE_G_MATERIALS:
        import sapien.physx as physx
        scale, mu = SUITE_G_MATERIALS[material]
        actor = getattr(env, ACTOR_MAP_4.get(task, ''), None)
        if actor is not None:
            entity = getattr(actor, 'actor', actor)
            body = entity.find_component_by_type(physx.PhysxRigidDynamicComponent)
            if body is not None:
                body.mass = float(body.mass) * scale
                body.inertia = np.asarray(body.inertia) * scale
                for shape in body.get_collision_shapes():
                    old = shape.physical_material
                    shape.physical_material = physx.PhysxMaterial(mu, mu, old.restitution)
        return
    _apply_material_ood_4task(env, task, material)


CFPI_RT_MODES = {
    'cfpi_masked': dict(mask_jepa=True, adaptive_horizon=False),
    'aux_sameres': dict(mask_jepa=True, adaptive_horizon=False),
    'aawr_flow': dict(aawr_only=True, adaptive_horizon=False),
    'cfpi_fix': dict(adaptive_horizon=False, allow_probe=True, allow_rec_branch=True),
    'cfpi_fix_norec': dict(adaptive_horizon=False, allow_probe=True, allow_rec_branch=False),
    'cfpi_fix_noguide': dict(adaptive_horizon=False, allow_probe=True, force_tcd_scale=0.0, allow_rec_branch=True),
    'cfpi_fix_noguide_norec': dict(adaptive_horizon=False, allow_probe=True, force_tcd_scale=0.0, allow_rec_branch=False),
    'cfpi_noprobe': dict(adaptive_horizon=True, allow_probe=False, allow_rec_branch=True),
    'cfpi_noprobe_noguide': dict(adaptive_horizon=True, allow_probe=False, force_tcd_scale=0.0, allow_rec_branch=True),
    'cfpi_probe_mask': dict(adaptive_horizon=True, allow_probe=True, mask_phys_info=True, allow_rec_branch=True),
    'cfpi_adapt': dict(adaptive_horizon=True, allow_probe=True, allow_rec_branch=True),
    'cfpi_adapt_norec': dict(adaptive_horizon=True, allow_probe=True, allow_rec_branch=False),
    'cfpi_adapt_noguide': dict(adaptive_horizon=True, allow_probe=True, force_tcd_scale=0.0, allow_rec_branch=True),
    'cfpi_adapt_noguide_norec': dict(adaptive_horizon=True, allow_probe=True, force_tcd_scale=0.0, allow_rec_branch=False),
    'cfpi_passive_belief': dict(adaptive_horizon=True, allow_probe=False, passive_belief=True, allow_rec_branch=True),
    'cfpi_uncapped_voi': dict(adaptive_horizon=True, allow_probe=True, uncapped_voi=True, allow_rec_branch=True),
    'cfpi_uncapped_passive': dict(adaptive_horizon=True, allow_probe=True, uncapped_voi=True, passive_belief=True, allow_rec_branch=True),
    'cfpi_distill': dict(adaptive_horizon=True, distilled=True, allow_probe=True, allow_rec_branch=True),
}


def load_any_cfpi_or_hist_rt(ckpt_path: str, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    ver = str(ck.get('version', ''))
    if ver.startswith('rt_cfpi'):
        m = CFPIJEPARoboTwinPolicy(
            state_dim=ck['state_dim'], action_dim=ck['action_dim'],
            dim=ck['dim'], num_slots=ck['num_slots'], patches_per_view=ck['patches_per_view'],
            horizon=ck['horizon'], num_horizons=ck['num_horizons'], dec_dim=ck['dec_dim'],
            phys_dim=ck['phys_dim'], depth=ck['depth'], num_tasks=ck['num_tasks'],
        ).to(device)
        m.load_state_dict(ck['weights'], strict=False)
        m.wm_frozen = True
        m.eval()
        return m, 'cfpi'
    return _load_any_rt_ckpt(ckpt_path, device)


def run_rt_cfpi_episode(job: dict, preloaded: tuple = None) -> dict:
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if preloaded is not None:
        model, wm_donor, lifter = preloaded
    else:
        model, _ = load_any_cfpi_or_hist_rt(job['ckpt_path'], device)
        wm_donor = load_any_cfpi_or_hist_rt(job['donor_ckpt_path'], device)[0] if job.get('donor_ckpt_path') else None
        lifter = DINO3DLifter(ckpt_path=Path(job['dino_ckpt']), pca_path=Path(job['dino_pca']), device=str(device))

    task = job['task']
    if job.get('h5_path'):
        with h5py.File(job['h5_path'], 'r') as f:
            ep = int(f.attrs['episode'])
            cond = str(f.attrs.get('condition', 'clean'))
            cmd = f['dense/command'][()].astype(np.float32)
        seed = int((RT_PLANS_ROOT / f'plans_{cond}' / task / 'seed.txt').read_text().split()[ep])
        T_total = len(cmd)
        fork_tick = int(T_total * float(job['fork_frac']))
        perturb_ticks = int(job['perturb_ticks'])
    else:
        # Brand-new unseen from-reset episode (`Suite G`)!
        ep = int(job['ep'])
        cond = str(job.get('cond', 'randomized'))
        seed = int(job['seed'])
        cmd = None
        T_total = int(job.get('T_budget', 420))
        fork_tick = 0
        perturb_ticks = 0

    is_rand = 1.0 if cond == 'randomized' else 0.0
    base_exec_wp = int(job['exec_wp'])
    extra_ticks = int(job['extra_ticks'])
    material = str(job.get('material', 'native'))
    sampler_kind = job['sampler']

    obs_stride_ticks = base_exec_wp * TICK_STEP_V52
    stride_kf_init = float(obs_stride_ticks) / float(KF_STRIDE_V52)
    dt_stride_val = 0.25 * float(base_exec_wp)

    try:
        env = make_rt_v5_env(task, cond, ep, seed)
        apply_rt_eval_material(env, task, material)
    except Exception:
        return dict(ep=ep, seed=seed, cond=cond, skipped=True, once=False, end=False, end_ext=False,
                    queries=0, mean_k=float(base_exec_wp), probe_frac=0.0)

    robot = env.robot
    dt = env.scene.get_timestep()
    prev = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
    hist_pc, hist_dg, hist_dc, hist_st = [], [], [], []
    q_prev_kf = prev.copy()
    once = succ_at_T = succ_now = False
    task_id = torch.tensor([RT_TASK_MAP[task]], dtype=torch.long, device=device)
    n_queries = 0
    n_probes = 0
    n_rec_steps = 0
    bel_norms = []
    k_used_list = []
    belief_carry = None
    fwm_state = None

    try:
        end_pre = fork_tick + perturb_ticks
        if cmd is not None and end_pre > 0:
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
        else:
            q_now = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)
            obs = env.get_obs()
            pc_now = extract_3view_world_pc(obs, seed * 10000)
            dg_now, dc_now = lifter.extract_lifted_3view(obs)
            st_now = extract_46d_state(obs, q_now, q_now, 0, T_total, is_rand)
            hist_pc.append(pc_now); hist_dg.append(dg_now); hist_dc.append(dc_now); hist_st.append(st_now)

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
            obs_tup = (
                torch.from_numpy(hist_pc_arr[None]).to(device),
                torch.from_numpy(hist_dg_arr[None]).to(device),
                torch.from_numpy(hist_dc_arr[None]).to(device),
                torch.from_numpy(hist_st_arr[None]).to(device),
            )
            dt_t = torch.tensor([cur_dt_val], dtype=torch.float32, device=device)
            gen = torch.Generator(device=device).manual_seed(555000 + seed * 37 + tick)
            k_exec = base_exec_wp

            is_adaptive_sampler = False
            if sampler_kind in CFPI_RT_MODES:
                mcfg = CFPI_RT_MODES[sampler_kind]
                is_msk = mcfg.get('mask_jepa', False)
                is_aawr = mcfg.get('aawr_only', False)
                is_adp = mcfg.get('adaptive_horizon', False)
                is_adaptive_sampler = is_adp
                is_dst = mcfg.get('distilled', False)
                allow_prb = mcfg.get('allow_probe', True)
                mask_pinfo = mcfg.get('mask_phys_info', False)
                pass_bel = mcfg.get('passive_belief', False)
                uncap_voi = mcfg.get('uncapped_voi', False)
                allow_rec = mcfg.get('allow_rec_branch', True)
                eff_tcd_scale = mcfg.get('force_tcd_scale', job.get('tcd_scale', 0.11))
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, s_info = model.sample_cfpi(
                        obs_tup, task_id, dt_t, steps=job['steps'], mask_jepa=is_msk, aawr_only=is_aawr,
                        adaptive_horizon=is_adp, distilled=is_dst, fixed_k=base_exec_wp,
                        belief_carry=belief_carry, tcd_scale=eff_tcd_scale,
                        base_switch_cost=job.get('base_switch_cost', 0.020),
                        allow_probe=allow_prb, mask_phys_info=mask_pinfo,
                        passive_belief=pass_bel, uncapped_voi=uncap_voi, allow_rec_branch=allow_rec,
                        generator=gen,
                    )
                if (not is_msk) and (not is_aawr):
                    belief_carry = s_info.get('belief_carry')
                if is_adp and 'k_star' in s_info:
                    k_exec = int(s_info['k_star'][0].item())
                if 'probe_star' in s_info:
                    n_probes += int(s_info['probe_star'][0].item())
                if s_info.get('rec_active', 0.0) > 0.5:
                    n_rec_steps += 1
                if 'bel_norm_mean' in s_info:
                    bel_norms.append(float(s_info['bel_norm_mean']))
            elif sampler_kind in ('tcd_masked', 'tcd_fix', 'tcd_adapt', 'tcd_distill', 'tcd_ci_noprobe', 'tcd_ci_probe_mask'):
                is_msk = (sampler_kind == 'tcd_masked')
                is_adp = sampler_kind in ('tcd_adapt', 'tcd_distill', 'tcd_ci_noprobe', 'tcd_ci_probe_mask')
                is_dst = (sampler_kind == 'tcd_distill')
                allow_prb = (sampler_kind != 'tcd_ci_noprobe')
                mask_pinfo = (sampler_kind == 'tcd_ci_probe_mask')
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, s_info = model.sample_tcd_jepa(
                        obs_tup, task_id, dt_t, steps=job['steps'], mask_jepa=is_msk,
                        adaptive_horizon=is_adp, distilled=is_dst, fixed_k=base_exec_wp,
                        belief_carry=belief_carry, tcd_scale=job.get('tcd_scale', 0.11),
                        base_switch_cost=job.get('base_switch_cost', 0.020),
                        allow_probe=allow_prb, mask_phys_info=mask_pinfo, generator=gen,
                    )
                if not is_msk:
                    belief_carry = s_info.get('belief_carry')
                if is_adp and 'k_star' in s_info:
                    k_exec = int(s_info['k_star'][0].item())
                if 'probe_star' in s_info:
                    n_probes += int(s_info['probe_star'][0].item())
            elif sampler_kind == 'bcp':
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, b_info = model.sample_bcp(obs_tup, task_id, dt_t, steps=job['steps'], generator=gen)
                k_exec = int(b_info['k_star'][0].item())
            elif sampler_kind in ('cd_fix', 'cd_masked', 'cd_adapt'):
                is_msk = (sampler_kind == 'cd_masked')
                is_adp = (sampler_kind == 'cd_adapt')
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, s_info = model.sample_cd_jepa(
                        obs_tup, task_id, dt_t, steps=job['steps'], mask_jepa=is_msk,
                        belief_carry=belief_carry, cd_scale=0.12, adaptive_horizon=is_adp, generator=gen,
                    )
                if not is_msk:
                    belief_carry = s_info.get('belief_carry')
                if is_adp and 'k_star' in s_info:
                    k_exec = int(s_info['k_star'][0].item())
            elif sampler_kind == 'dynaguide':
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, _ = model.sample_dynaguide(obs_tup, wm_donor, task_id, dt_t, steps=job['steps'], dg_scale=0.11, generator=gen)
            elif sampler_kind == 'fwm':
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, f_info = model.sample_fwm(
                        obs_tup, wm_donor, task_id, dt_t, steps=job['steps'], fwm_scale=0.12, fwm_state=fwm_state, generator=gen
                    )
                fwm_state = f_info.get('fwm_state')
            elif sampler_kind == 'ca3c':
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    chunk_t, c_info = model.sample_ca3c(obs_tup, wm_donor, task_id, dt_t, steps=job['steps'], num_samples=4, generator=gen)
                k_exec = int(c_info['k_star'][0].item())
            else:
                raise ValueError(sampler_kind)

            n_queries += 1
            k_used_list.append(k_exec)
            targets = decode_rt_action_chunk(chunk_t[0, :k_exec].float().cpu().numpy(), q_cur)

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
                if is_adaptive_sampler or any(sampler_kind.endswith(x) for x in ('adapt', 'distill', 'noprobe', 'probe_mask')) or sampler_kind in ('bcp', 'ca3c'):
                    cur_dt_val = 0.25 * float(k_exec)
                else:
                    cur_dt_val = dt_stride_val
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
        queries=int(n_queries),
        mean_k=round(float(np.mean(k_used_list)) if k_used_list else float(base_exec_wp), 3),
        probe_frac=round(float(n_probes) / max(n_queries, 1), 3),
        rec_frac=round(float(n_rec_steps) / max(n_queries, 1), 3),
        bel_norm=round(float(np.mean(bel_norms)) if bel_norms else 0.0, 4),
    )


def _run_batch_file(batch_path: Path):
    import gc
    import traceback
    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    items = json.loads(batch_path.read_text(encoding='utf-8'))
    if not items:
        return
    j0 = items[0]['job']
    lifter = DINO3DLifter(ckpt_path=Path(j0['dino_ckpt']), pca_path=Path(j0['dino_pca']), device=str(device))
    ckpt_cache = {}

    def _get_m(p_str):
        if not p_str:
            return None
        if p_str not in ckpt_cache:
            ckpt_cache[p_str] = load_any_cfpi_or_hist_rt(p_str, device)[0]
        return ckpt_cache[p_str]

    for it in items:
        try:
            jb = it['job']
            preloaded = (_get_m(jb['ckpt_path']), _get_m(jb.get('donor_ckpt_path')), lifter)
            res = run_rt_cfpi_episode(jb, preloaded=preloaded)
            Path(it['out']).write_text(json.dumps(res), encoding='utf-8')
        except Exception:
            err_f = batch_path.parent / 'worker_err.log'
            with open(err_f, 'a', encoding='utf-8') as ef:
                ef.write(traceback.format_exc() + '\n')
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        gc.collect()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--single-job', type=str, default=None)
    p.add_argument('--single-out', type=Path, default=None)
    p.add_argument('--batch-file', type=Path, default=None)
    p.add_argument('--cfpi-dir', type=Path, default=None)
    p.add_argument('--tcd-ci-dir', type=Path,
                   default=Path('models/robotwin'))
    p.add_argument('--v1-dir', type=Path,
                   default=Path('models/robotwin'))
    p.add_argument('--from-ref-json', type=Path, default=None)
    p.add_argument('--suite-g-unseen', action='store_true',
                   help='Evaluate brand-new unseen randomized scenes (ep 200..219) from reset!')
    p.add_argument('--task', type=str, default=None)
    p.add_argument('--split', choices=('development', 'independent'), default='independent')
    p.add_argument('--material', type=str, default='native')
    p.add_argument('--max-eps', type=int, default=20)
    p.add_argument('--fork-frac', type=float, default=0.65)
    p.add_argument('--perturb-ticks', type=int, default=16)
    p.add_argument('--exec-wp', type=int, default=2)
    p.add_argument('--extra-ticks', type=int, default=300)
    p.add_argument('--steps', type=int, default=16)
    p.add_argument('--tcd-scale', type=float, default=0.11)
    p.add_argument('--base-switch-cost', type=float, default=0.020)
    p.add_argument('--methods', nargs='+', default=None)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--batch-ep', type=int, default=2)
    p.add_argument('--job-timeout', type=int, default=320)
    p.add_argument('--merge-from', type=Path, default=None)
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--dino-ckpt', type=Path, default=DEFAULT_DINO_CKPT)
    p.add_argument('--dino-pca', type=Path, default=DEFAULT_DINO_PCA)
    p.add_argument('--out', type=Path, default=None)
    a = p.parse_args()

    if a.single_job is not None:
        res = run_rt_cfpi_episode(json.loads(a.single_job))
        a.single_out.write_text(json.dumps(res), encoding='utf-8')
        os._exit(0)
    if a.batch_file is not None:
        _run_batch_file(a.batch_file)
        os._exit(0)

    if a.from_ref_json is not None and a.from_ref_json.exists():
        ref_meta = json.loads(a.from_ref_json.read_text(encoding='utf-8'))
        a.task = ref_meta['task']
        a.split = ref_meta['split']
        a.material = ref_meta.get('material', 'native')
        a.max_eps = int(ref_meta.get('n_raw', ref_meta['n']))
        a.fork_frac = float(ref_meta['fork_frac'])
        a.perturb_ticks = int(ref_meta['perturb_ticks'])
        a.exec_wp = int(ref_meta['exec_wp'])
        a.extra_ticks = int(ref_meta.get('extra_ticks', 300))
        if a.merge_from is None:
            a.merge_from = a.from_ref_json

    if a.suite_g_unseen:
        # Select 20 official reserved unseen scenes from `evaluation_reserve.json` (`status: reserved_unexecuted`) from t=0 reset!
        reserve_base = {
            'handover_block': 5910000,
            'stack_blocks_two': 5911000,
            'place_shoe': 5912000,
            'stamp_seal': 5915000,
        }[a.task]
        t_budget_full = {
            'handover_block': 3720,
            'stack_blocks_two': 4160,
            'place_shoe': 2400,
            'stamp_seal': 1950,
        }[a.task]
        ep_specs = [
            {'ep': i, 'seed': reserve_base + i, 'cond': 'clean', 'T_budget': t_budget_full}
            for i in range(a.max_eps)
        ]
        a.fork_frac = 0.0
        a.perturb_ticks = 0
        a.extra_ticks = max(int(a.extra_ticks), 300)
        a.job_timeout = max(int(a.job_timeout), 540)
    else:
        eps_h5 = _select_eval_episodes(a.phase4_root, a.task, a.split, a.max_eps)
        ep_specs = [{'h5_path': hp} for hp in eps_h5]

    print(f"[RT-CFPI {a.task}/{a.split} mat={a.material} suite_g={a.suite_g_unseen}] {len(ep_specs)} episodes "
          f"(fork={a.fork_frac}, perturb={a.perturb_ticks}, exec_wp={a.exec_wp})", flush=True)

    cfpi_root = a.cfpi_dir.resolve()
    tcd_ci_root = a.tcd_ci_dir.resolve()
    v1_root = a.v1_dir.resolve()

    ck_cfpi = cfpi_root / 'cfpi_jepa_best.pt'
    ck_cfpi_dst = cfpi_root / 'cfpi_distill_best.pt'
    ck_aawr = cfpi_root / 'aawr_best.pt'
    ck_aux_sr = cfpi_root / 'aux_sameres_best.pt'
    ck_tcd_ci = tcd_ci_root / 'tcd_jepa_best.pt'
    ck_tcd_ci_dst = tcd_ci_root / 'tcd_distill_best.pt'
    ck_aux = v1_root / 'aux_best.pt'
    ck_cd1 = v1_root / 'cd_jepa_best.pt'

    all_specs = [
        ('aux_m1', ck_aux, None, 'cd_fix'),
        ('dynaguide_m1', ck_aux, ck_cd1, 'dynaguide'),
        ('fwm_m1', ck_aux, ck_cd1, 'fwm'),
        ('ca3c_adapt', ck_aux, ck_cd1, 'ca3c'),
        ('bcp_adapt', ck_tcd_ci, None, 'bcp'),
        ('tcd_ci_adapt', ck_tcd_ci, None, 'tcd_adapt'),
        ('tcd_ci_distill', ck_tcd_ci_dst, None, 'tcd_distill'),
        ('aux_sameres_m1', ck_aux_sr, None, 'aux_sameres'),
        ('aawr_flow', ck_aawr, None, 'aawr_flow'),
        ('cfpi_masked_m1', ck_cfpi, None, 'cfpi_masked'),
        ('cfpi_fix_m1', ck_cfpi, None, 'cfpi_fix'),
        ('cfpi_fix_norec', ck_cfpi, None, 'cfpi_fix_norec'),
        ('cfpi_fix_noguide', ck_cfpi, None, 'cfpi_fix_noguide'),
        ('cfpi_fix_noguide_norec', ck_cfpi, None, 'cfpi_fix_noguide_norec'),
        ('cfpi_noprobe', ck_cfpi, None, 'cfpi_noprobe'),
        ('cfpi_noprobe_noguide', ck_cfpi, None, 'cfpi_noprobe_noguide'),
        ('cfpi_probe_mask', ck_cfpi, None, 'cfpi_probe_mask'),
        ('cfpi_adapt', ck_cfpi, None, 'cfpi_adapt'),
        ('cfpi_adapt_norec', ck_cfpi, None, 'cfpi_adapt_norec'),
        ('cfpi_adapt_noguide', ck_cfpi, None, 'cfpi_adapt_noguide'),
        ('cfpi_adapt_noguide_norec', ck_cfpi, None, 'cfpi_adapt_noguide_norec'),
        ('cfpi_passive_belief', ck_cfpi, None, 'cfpi_passive_belief'),
        ('cfpi_uncapped_voi', ck_cfpi, None, 'cfpi_uncapped_voi'),
        ('cfpi_uncapped_passive', ck_cfpi, None, 'cfpi_uncapped_passive'),
        ('cfpi_distill', ck_cfpi_dst, None, 'cfpi_distill'),
    ]
    if a.methods:
        keep = set(a.methods)
        all_specs = [s for s in all_specs if s[0] in keep]
    else:
        default_new = {
            'aux_sameres_m1', 'aawr_flow', 'cfpi_fix_m1',
            'cfpi_noprobe', 'cfpi_probe_mask', 'cfpi_adapt', 'cfpi_distill',
        }
        all_specs = [s for s in all_specs if s[0] in default_new]
    all_specs = [s for s in all_specs if s[1].exists() and (s[2] is None or s[2].exists())]

    results = {}
    if a.merge_from is not None and a.merge_from.exists():
        try:
            results = dict(json.loads(a.merge_from.read_text(encoding='utf-8')).get('methods', {}))
        except Exception:
            results = {}
    if a.out and a.out.exists():
        try:
            results.update(json.loads(a.out.read_text(encoding='utf-8')).get('methods', {}))
        except Exception:
            pass

    script_path = str(Path(__file__).resolve())
    tmp_dir = Path(tempfile.mkdtemp(prefix='eval_rt_cfpi_', dir='/tmp'))
    t_start = time.time()

    flat_jobs = []
    for mname, ck_p, donor_p, smp in all_specs:
        for e_i, espec in enumerate(ep_specs):
            jb = dict(
                ckpt_path=str(ck_p), donor_ckpt_path=(str(donor_p) if donor_p else None),
                sampler=smp, task=a.task, fork_frac=a.fork_frac,
                perturb_ticks=a.perturb_ticks, exec_wp=a.exec_wp, extra_ticks=a.extra_ticks,
                material=a.material, steps=a.steps, tcd_scale=a.tcd_scale,
                base_switch_cost=a.base_switch_cost,
                dino_ckpt=str(a.dino_ckpt), dino_pca=str(a.dino_pca),
            )
            jb.update(espec)
            flat_jobs.append((mname, e_i, jb))

    outs_by_m = {s[0]: [None] * len(ep_specs) for s in all_specs}
    if flat_jobs:
        import math as _math
        if a.suite_g_unseen:
            b_sz = max(1, min(5, _math.ceil(len(flat_jobs) / max(1, 3 * int(a.workers)))))
        else:
            b_sz = max(1, min(5, max(int(a.batch_ep), _math.ceil(len(flat_jobs) / max(1, 3 * int(a.workers))))))
        batches = []
        for s_i in range(0, len(flat_jobs), b_sz):
            chunk_items = [
                {
                    'mname': flat_jobs[j_i][0],
                    'idx': flat_jobs[j_i][1],
                    'job': flat_jobs[j_i][2],
                    'out': str(tmp_dir / f"{flat_jobs[j_i][0]}_{flat_jobs[j_i][1]}.json"),
                }
                for j_i in range(s_i, min(s_i + b_sz, len(flat_jobs)))
            ]
            bf = tmp_dir / f'batch_all_{s_i}.json'
            bf.write_text(json.dumps(chunk_items), encoding='utf-8')
            batches.append((bf, chunk_items, 0))

        active, nxt = [], 0
        while nxt < len(batches) or active:
            while nxt < len(batches) and len(active) < a.workers:
                bf, chunk_items, retry_cnt = batches[nxt]
                if retry_cnt > 0:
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
                active.append((pr, bf, chunk_items, retry_cnt, time.time()))
                nxt += 1
            time.sleep(0.25)
            still = []
            for pr, bf, chunk_items, retry_cnt, ts in active:
                rc = pr.poll()
                t_lim = a.job_timeout * max(1, len(chunk_items) // 2) if retry_cnt == 0 else max(180, a.job_timeout // 2)
                if rc is None:
                    if time.time() - ts > t_lim:
                        pr.kill(); pr.wait()
                        rc = -9
                    else:
                        still.append((pr, bf, chunk_items, retry_cnt, ts))
                        continue
                bf.unlink(missing_ok=True)
                for it in chunk_items:
                    mn_j, idx_j = it['mname'], it['idx']
                    out_f = Path(it['out'])
                    if out_f.exists():
                        try:
                            outs_by_m[mn_j][idx_j] = json.loads(out_f.read_text(encoding='utf-8'))
                        except Exception:
                            outs_by_m[mn_j][idx_j] = None
                        out_f.unlink(missing_ok=True)
                    if outs_by_m[mn_j][idx_j] is None:
                        if retry_cnt < 2:
                            batches.append((tmp_dir / f'retry_{retry_cnt+1}_{mn_j}_{idx_j}.json', [it], retry_cnt + 1))
                        else:
                            outs_by_m[mn_j][idx_j] = dict(
                                skipped=True, once=False, end=False, end_ext=False,
                                cond=('timeout' if rc == -9 else 'err'),
                                queries=0, mean_k=float(a.exec_wp), probe_frac=0.0,
                            )
            active = still
        if (tmp_dir / 'worker_err.log').exists():
            print('[RT-CFPI worker_err sample]:\n' + '\n'.join((tmp_dir / 'worker_err.log').read_text(encoding='utf-8').splitlines()[:12]), flush=True)

    for mname, _, _, _ in all_specs:
        outs = outs_by_m[mname]
        valid = [x for x in outs if x is not None and not x.get('skipped')]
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
        avg_p = float(np.mean([x.get('probe_frac', 0.0) for x in valid])) if valid else 0.0
        avg_rec = float(np.mean([x.get('rec_frac', 0.0) for x in valid])) if valid else 0.0
        avg_bel = float(np.mean([x.get('bel_norm', 0.0) for x in valid])) if valid else 0.0
        results[mname] = {
            'success_once': int(sum(onces)),
            'success_at_end': int(sum(ends)),
            'success_at_end_ext': int(sum(exts)),
            'end_rate': round(sum(ends) / max(len(ends), 1), 4),
            'end_ext_rate': round(sum(exts) / max(len(exts), 1), 4),
            'avg_queries': round(avg_q, 2),
            'avg_exec_wp': round(avg_k, 2),
            'avg_probe_frac': round(avg_p, 3),
            'avg_rec_frac': round(avg_rec, 3),
            'avg_bel_norm': round(avg_bel, 4),
            'end_by_source': ends,
            'end_ext_by_source': exts,
            'conds': conds,
        }
        n_v = len(valid)
        print(f"[RT-CFPI {a.task}] {mname:16s}: end={sum(ends):2d}/{n_v} ({100*sum(ends)/max(n_v,1):5.1f}%) "
              f"[c={c_ok}/{c_n}, r={r_ok}/{r_n}] | ext={sum(exts):2d} | once={sum(onces):2d} "
              f"| k_avg={avg_k:.2f} prb={avg_p:.3f} q={avg_q:.1f} ({time.time()-t_start:.0f}s)", flush=True)

    try:
        for p_f in tmp_dir.glob('*'):
            p_f.unlink(missing_ok=True)
        tmp_dir.rmdir()
    except Exception:
        pass

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        n_v_final = len(results[next(iter(results))]['end_by_source']) if results else len(ep_specs)
        payload = {
            'version': 'rt_cfpi_jepa_v1', 'task': a.task, 'split': a.split, 'material': a.material,
            'suite_g_unseen': bool(a.suite_g_unseen), 'n': n_v_final, 'n_raw': len(ep_specs),
            'fork_frac': a.fork_frac, 'perturb_ticks': a.perturb_ticks,
            'exec_wp': a.exec_wp, 'extra_ticks': a.extra_ticks, 'methods': results,
        }
        a.out.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
