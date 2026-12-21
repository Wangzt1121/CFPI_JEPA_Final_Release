"""Unified 2-Task ManiSkill3 Closed-Loop Evaluator for `CFPI-JEPA`, `CFPI-Distill`, Matched-Resource Baselines
(`Aux-SameRes` & `AAWR-Flow`), Historical Baselines, and New Unseen `PhysOOD-Confirm48`.

Supports:
  1. Standard `1,440`-ep 2-task benchmark (`Dev48`, `Indep48`, `Reserved48` at `exec=2` & `exec=4`),
     merging seamlessly with verified 15-method JSONs in `exp_ms_2task_tcd/`!
  2. Held-out `288`-ep `PhysOOD48` (`seeds 8800000..8800047`, `heavy_slip (2.0, 0.16)` & `light_slip (0.5, 0.16)`),
     merging with verified 10-method JSONs in `exp_ms_2task_tcd/`.
  3. Brand-New Unseen `288`-ep `PhysOOD-Confirm48` (`--confirm-unseen`, `seeds 9900000..9900047`,
     unseen extreme physics `ultra_heavy_slip (2.25, 0.15)` & `feather_slip (0.45, 0.15)`), evaluating
     all historical & new baselines in one locked confirmation pass!
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from cfpi_jepa import CFPIJEPAManiSkillPolicy
from dataset_ms import TASK_MAP
from eval_ms_tcd_jepa import _load_ms_cd_v1, _load_ms_tcd
from rft_common import (
    CHUNK,
    MAX_STEPS,
    TAKEOVER,
    History,
    actor_of,
    dp3_chunk,
    execute,
    load_dp3,
    make_env,
    observe,
    perturb,
    perturb_hard,
    restore,
    tree_cpu,
)

MS_EVAL_MATERIALS = {
    'native': (1.00, 0.85),
    'heavy_slip': (2.00, 0.16),
    'light_slip': (0.50, 0.16),
    'ultra_heavy_slip': (2.25, 0.15),
    'feather_slip': (0.45, 0.15),
}


def apply_ms_eval_material(env, task: str, material: str, seeds: list):
    b = env.unwrapped
    if material == 'native':
        env.reset(seed=list(map(int, seeds)))
        return
    import sapien.physx as physx
    scale, mu_phys = MS_EVAL_MATERIALS[material]
    orig_load = b._load_scene

    def _wrapped_load(options):
        orig_load(options)
        act = actor_of(b, task)
        for obj in act._objs:
            c = obj.find_component_by_type(physx.PhysxRigidDynamicComponent)
            if c is not None:
                c.mass = float(c.mass) * scale
                c.inertia = np.asarray(c.inertia) * scale
                for s in c.get_collision_shapes():
                    old = s.physical_material
                    s.physical_material = physx.PhysxMaterial(mu_phys, mu_phys, old.restitution)
        for link in b.agent.robot.get_links():
            if 'finger' in link.name:
                for obj in link._objs:
                    for s in obj.get_collision_shapes():
                        old = s.physical_material
                        s.physical_material = physx.PhysxMaterial(mu_phys, mu_phys, old.restitution)

    b._load_scene = _wrapped_load
    try:
        env.reset(seed=list(map(int, seeds)), options={'reconfigure': True})
    finally:
        b._load_scene = orig_load


@torch.no_grad()
def _run_prefix_mat_cfpi(task: str, seeds: list, dp, material: str, *, perturb_fn=perturb, perturb_steps=(12, 13)):
    env = make_env(task, len(seeds))
    apply_ms_eval_material(env, task, material, seeds)
    b = env.unwrapped
    pc, prop, goal = observe(b, task)
    hist = History(pc, prop, goal)
    proposal = None
    for t in range(0, TAKEOVER):
        if t % CHUNK == 0:
            proposal = dp3_chunk(dp, hist, seeds, t)
        cmd = proposal[:, t % CHUNK].copy()
        if t in perturb_steps:
            perturb_fn(cmd, seeds, task)
        _, actual = execute(b, cmd)
        pc, prop, goal = observe(b, task)
        hist.push(pc, prop, goal, actual)
    saved = (tree_cpu(b.get_state_dict()), tree_cpu(b.agent.controller.get_state()))
    return env, saved, hist


def load_ms_cfpi(ckpt_path: Path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = CFPIJEPAManiSkillPolicy(dim=320, depth=6, horizon=12, num_horizons=4).to(device)
    m.load_state_dict(ck['weights'], strict=False)
    m.wm_frozen = True
    m.eval()
    return m


CFPI_MS_MODES = {
    'cfpi_masked': dict(mask_jepa=True, adaptive_horizon=False),
    'aux_sameres': dict(mask_jepa=True, adaptive_horizon=False),
    'aawr_flow': dict(aawr_only=True, adaptive_horizon=False),
    'cfpi_fix': dict(adaptive_horizon=False, allow_probe=True),
    'cfpi_fix_noguide': dict(adaptive_horizon=False, allow_probe=True, force_tcd_scale=0.0),
    'cfpi_noprobe': dict(adaptive_horizon=True, allow_probe=False),
    'cfpi_noprobe_noguide': dict(adaptive_horizon=True, allow_probe=False, force_tcd_scale=0.0),
    'cfpi_probe_mask': dict(adaptive_horizon=True, allow_probe=True, mask_phys_info=True),
    'cfpi_adapt': dict(adaptive_horizon=True, allow_probe=True),
    'cfpi_adapt_noguide': dict(adaptive_horizon=True, allow_probe=True, force_tcd_scale=0.0),
    'cfpi_passive_belief': dict(adaptive_horizon=True, allow_probe=False, passive_belief=True),
    'cfpi_uncapped_voi': dict(adaptive_horizon=True, allow_probe=True, uncapped_voi=True),
    'cfpi_uncapped_passive': dict(adaptive_horizon=True, allow_probe=True, uncapped_voi=True, passive_belief=True),
    'cfpi_distill': dict(adaptive_horizon=True, distilled=True, allow_probe=True),
}


def eval_ms_cfpi_condition(task: str, seeds, condition: str, specs: list, device,
                           material: str = 'native', batch_size: int = 16,
                           steps: int = 12, exec_steps: int = 2, tcd_scale: float = 0.18):
    dp = load_dp3(task) if condition != 'normal' else None
    results = {
        s['name']: {'once': [], 'end': [], 'queries': [], 'mean_k': [], 'probe_frac': [], 'dv_norm': [], 'bel_norm': []}
        for s in specs
    }
    tid_val = TASK_MAP[task]

    for off in range(0, len(seeds), batch_size):
        b_seeds = [int(s) for s in seeds[off:off + batch_size]]
        B = len(b_seeds)
        if condition == 'normal':
            env = make_env(task, B)
            apply_ms_eval_material(env, task, material, b_seeds)
            saved, hist0, start_t = None, None, 0
        elif condition == 'recovery':
            env, saved, hist0 = _run_prefix_mat_cfpi(task, b_seeds, dp, material, perturb_fn=perturb, perturb_steps=(12, 13))
            start_t = TAKEOVER
        elif condition == 'hard_recovery':
            env, saved, hist0 = _run_prefix_mat_cfpi(task, b_seeds, dp, material, perturb_fn=perturb_hard, perturb_steps=(12, 13, 14))
            start_t = TAKEOVER
        else:
            raise ValueError(condition)

        try:
            b = env.unwrapped
            for sp in specs:
                env.reset(seed=b_seeds)
                if condition == 'normal':
                    pc, prop, goal = observe(b, task)
                    hist = History(pc, prop, goal)
                else:
                    restore(b, saved, TAKEOVER)
                    hist = hist0.copy()

                succ_seq = []
                task_id = torch.full((B,), tid_val, dtype=torch.long, device=device)
                rem_steps = np.zeros(B, dtype=np.int32)
                cur_chunks = np.zeros((B, 12, 4), dtype=np.float32)
                chunk_ptr = np.zeros(B, dtype=np.int32)
                q_counts = np.zeros(B, dtype=np.int32)
                k_sums = np.zeros(B, dtype=np.float32)
                prb_sums = np.zeros(B, dtype=np.float32)
                dv_list = []
                bel_list = []
                belief_carry = None
                fwm_state = None
                cur_dt_vec = torch.full((B,), 0.25 * float(exec_steps), dtype=torch.float32, device=device)

                for t in range(start_t, MAX_STEPS):
                    need_plan = (rem_steps <= 0)
                    if need_plan.any():
                        kp = np.flatnonzero(need_plan)
                        kp_t = torch.as_tensor(kp, dtype=torch.long, device=device)
                        obs = hist.obs()
                        pc_t = torch.from_numpy(obs['pc'][kp]).to(device)
                        st_t = torch.from_numpy(np.concatenate([obs['prop'][kp], obs['goal'][kp], obs['prev'][kp]], axis=-1)).to(device)
                        obs_tup = (pc_t, st_t)
                        tid_sub = task_id[kp_t]
                        dt_sub = cur_dt_vec[kp_t]
                        gen = torch.Generator(device=device).manual_seed(777000 + b_seeds[0] * 31 + t * 17)
                        kind = sp['kind']
                        prb_sub = np.zeros(len(kp), dtype=np.float32)

                        if kind in CFPI_MS_MODES:
                            mcfg = CFPI_MS_MODES[kind]
                            is_msk = mcfg.get('mask_jepa', False)
                            is_aawr = mcfg.get('aawr_only', False)
                            is_adp = mcfg.get('adaptive_horizon', False)
                            is_dst = mcfg.get('distilled', False)
                            allow_prb = mcfg.get('allow_probe', True)
                            mask_pinfo = mcfg.get('mask_phys_info', False)
                            pass_bel = mcfg.get('passive_belief', False)
                            uncap_voi = mcfg.get('uncapped_voi', False)
                            eff_tcd_scale = mcfg.get('force_tcd_scale', tcd_scale)
                            dt_in = torch.full((len(kp),), 0.50, dtype=torch.float32, device=device) if is_adp else dt_sub
                            sub_carry = None
                            if (belief_carry is not None) and (not is_msk) and (not is_aawr):
                                sub_carry = {k_c: v_c[kp_t] for k_c, v_c in belief_carry.items()}
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, inf = sp['model'].sample_cfpi(
                                    obs_tup, tid_sub, dt_in, steps=steps, mask_jepa=is_msk, aawr_only=is_aawr,
                                    adaptive_horizon=is_adp, distilled=is_dst, fixed_k=exec_steps,
                                    belief_carry=sub_carry, tcd_scale=eff_tcd_scale, base_switch_cost=0.008,
                                    allow_probe=allow_prb, mask_phys_info=mask_pinfo,
                                    passive_belief=pass_bel, uncapped_voi=uncap_voi, generator=gen,
                                )
                            if (not is_msk) and (not is_aawr) and ('belief_carry' in inf):
                                new_c = inf['belief_carry']
                                if belief_carry is None:
                                    # Initialize full B-sized carry buffer!
                                    belief_carry = {}
                                    for ck_k, ck_v in new_c.items():
                                        full_shape = (B,) + tuple(ck_v.shape[1:])
                                        buf_c = torch.zeros(full_shape, device=ck_v.device, dtype=ck_v.dtype)
                                        buf_c[kp_t] = ck_v
                                        belief_carry[ck_k] = buf_c
                                else:
                                    for ck_k, ck_v in new_c.items():
                                        belief_carry[ck_k][kp_t] = ck_v.to(belief_carry[ck_k].dtype)
                            ks_sub = inf['k_star'].cpu().numpy() if is_adp else np.full(len(kp), exec_steps, dtype=np.int32)
                            if 'probe_star' in inf:
                                prb_sub = inf['probe_star'].float().cpu().numpy()
                            if 'dv_norm_mean' in inf:
                                dv_list.append(inf['dv_norm_mean'])
                            if 'bel_norm_mean' in inf:
                                bel_list.append(inf['bel_norm_mean'])
                        elif kind in ('tcd_masked', 'tcd_fix', 'tcd_adapt', 'tcd_distill'):
                            is_msk = (kind == 'tcd_masked')
                            is_adp = kind in ('tcd_adapt', 'tcd_distill')
                            is_dst = (kind == 'tcd_distill')
                            dt_tcd = torch.full((len(kp),), 0.50, dtype=torch.float32, device=device) if is_adp else dt_sub
                            sub_carry = {k_c: v_c[kp_t] for k_c, v_c in belief_carry.items()} if (belief_carry is not None and not is_msk) else None
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, inf = sp['model'].sample_tcd_jepa(
                                    obs_tup, tid_sub, dt_tcd, steps=steps, mask_jepa=is_msk,
                                    adaptive_horizon=is_adp, distilled=is_dst, fixed_k=exec_steps,
                                    belief_carry=sub_carry, tcd_scale=0.22, generator=gen,
                                )
                            if (not is_msk) and ('belief_carry' in inf):
                                new_c = inf['belief_carry']
                                if belief_carry is None:
                                    belief_carry = {ck_k: torch.zeros((B,) + tuple(ck_v.shape[1:]), device=ck_v.device, dtype=ck_v.dtype) for ck_k, ck_v in new_c.items()}
                                for ck_k, ck_v in new_c.items():
                                    belief_carry[ck_k][kp_t] = ck_v.to(belief_carry[ck_k].dtype)
                            ks_sub = inf['k_star'].cpu().numpy() if is_adp else np.full(len(kp), exec_steps, dtype=np.int32)
                        elif kind == 'bcp':
                            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, binf = sp['model'].sample_bcp(obs_tup, tid_sub, dt_sub, steps=steps, generator=gen)
                            ks_sub = binf['k_star'].cpu().numpy()
                        elif kind in ('cd_fix', 'cd_adapt'):
                            is_adp = (kind == 'cd_adapt')
                            sub_carry = {k_c: v_c[kp_t] for k_c, v_c in belief_carry.items()} if belief_carry is not None else None
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, inf = sp['model'].sample_cd_jepa(
                                    obs_tup, tid_sub, dt_sub, steps=steps, mask_jepa=False,
                                    belief_carry=sub_carry, adaptive_horizon=is_adp, generator=gen,
                                )
                            if 'belief_carry' in inf:
                                new_c = inf['belief_carry']
                                if belief_carry is None:
                                    belief_carry = {ck_k: torch.zeros((B,) + tuple(ck_v.shape[1:]), device=ck_v.device, dtype=ck_v.dtype) for ck_k, ck_v in new_c.items()}
                                for ck_k, ck_v in new_c.items():
                                    belief_carry[ck_k][kp_t] = ck_v.to(belief_carry[ck_k].dtype)
                            ks_sub = inf['k_star'].cpu().numpy() if is_adp else np.full(len(kp), exec_steps, dtype=np.int32)
                        elif kind == 'dynaguide':
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, _ = sp['model'].sample_dynaguide(obs_tup, sp['donor'], tid_sub, dt_sub, steps=steps, dg_scale=0.20, generator=gen)
                            ks_sub = np.full(len(kp), exec_steps, dtype=np.int32)
                        elif kind == 'fwm':
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, finf = sp['model'].sample_fwm(obs_tup, sp['donor'], tid_sub, dt_sub, steps=steps, fwm_scale=0.22, fwm_state=fwm_state, generator=gen)
                            fwm_state = finf.get('fwm_state')
                            ks_sub = np.full(len(kp), exec_steps, dtype=np.int32)
                        elif kind == 'ca3c':
                            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, cinf = sp['model'].sample_ca3c(obs_tup, sp['donor'], tid_sub, dt_sub, steps=steps, num_samples=4, generator=gen)
                            ks_sub = cinf['k_star'].cpu().numpy()
                        else:
                            raise ValueError(kind)

                        chk_np = chk_s.float().cpu().numpy()
                        for loc_i, bi in enumerate(kp):
                            cur_chunks[bi] = chk_np[loc_i]
                            rem_steps[bi] = int(ks_sub[loc_i])
                            chunk_ptr[bi] = 0
                            q_counts[bi] += 1
                            k_sums[bi] += float(ks_sub[loc_i])
                            prb_sums[bi] += float(prb_sub[loc_i])
                            if kind in ('bcp', 'cd_adapt', 'ca3c'):
                                cur_dt_vec[bi] = 0.25 * float(ks_sub[loc_i])

                    cmd = cur_chunks[np.arange(B), chunk_ptr].copy()
                    chunk_ptr += 1
                    rem_steps -= 1
                    info, actual = execute(b, cmd)
                    pc, prop, goal = observe(b, task)
                    hist.push(pc, prop, goal, actual)
                    s_arr = info['success'].cpu().numpy() if torch.is_tensor(info['success']) else np.asarray(info['success'])
                    succ_seq.append(s_arr.reshape(-1).astype(bool))

                succ_arr = np.stack(succ_seq, axis=1)
                results[sp['name']]['once'].extend(succ_arr.any(axis=1).tolist())
                results[sp['name']]['end'].extend(succ_arr[:, -1].tolist())
                results[sp['name']]['queries'].extend(q_counts.tolist())
                results[sp['name']]['mean_k'].extend((k_sums / np.maximum(q_counts, 1)).tolist())
                results[sp['name']]['probe_frac'].extend((prb_sums / np.maximum(q_counts, 1)).tolist())
                if dv_list:
                    results[sp['name']]['dv_norm'].append(float(np.mean(dv_list)))
                if bel_list:
                    results[sp['name']]['bel_norm'].append(float(np.mean(bel_list)))
        finally:
            env.close()

    out = {'condition': condition, 'material': material, 'n': len(seeds), 'exec_steps': exec_steps, 'methods': {}}
    for sp in specs:
        nm = sp['name']
        end = np.asarray(results[nm]['end'], dtype=bool)
        once = np.asarray(results[nm]['once'], dtype=bool)
        out['methods'][nm] = {
            'success_once': int(once.sum()),
            'success_at_end': int(end.sum()),
            'end_rate': round(float(end.mean()), 4),
            'avg_queries': round(float(np.mean(results[nm]['queries'])), 2),
            'avg_exec_steps': round(float(np.mean(results[nm]['mean_k'])), 2),
            'avg_probe_frac': round(float(np.mean(results[nm]['probe_frac'])), 3),
            'avg_dv_norm': round(float(np.mean(results[nm]['dv_norm'])), 4) if results[nm]['dv_norm'] else 0.0,
            'avg_bel_norm': round(float(np.mean(results[nm]['bel_norm'])), 4) if results[nm]['bel_norm'] else 0.0,
            'end_by_source': end.tolist(),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cfpi-dir', type=Path, required=True)
    p.add_argument('--tcd-dir', type=Path,
                   default=Path('logs/results/main/maniskill3'))
    p.add_argument('--v1-dir', type=Path,
                   default=Path('models/maniskill3'))
    p.add_argument('--task', choices=('stack', 'pick'), required=True)
    p.add_argument('--suite', choices=('dev48', 'indep48', 'reserved48', 'physood48', 'confirm48'), required=True)
    p.add_argument('--material', choices=('native', 'heavy_slip', 'light_slip', 'ultra_heavy_slip', 'feather_slip'), default='native')
    p.add_argument('--exec-steps', type=int, default=2)
    p.add_argument('--steps', type=int, default=12)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--tcd-scale', type=float, default=0.18)
    p.add_argument('--methods', nargs='+', default=None)
    p.add_argument('--merge-from', type=Path, default=None)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed_map = {
        ('stack', 'dev48'): range(6200080, 6200128),
        ('stack', 'indep48'): range(7200000, 7200048),
        ('stack', 'reserved48'): range(5914000, 5914048),
        ('stack', 'physood48'): range(8800000, 8800048),
        ('stack', 'confirm48'): range(9900000, 9900048),
        ('pick', 'dev48'): range(6100080, 6100128),
        ('pick', 'indep48'): range(7100000, 7100048),
        ('pick', 'reserved48'): range(5913000, 5913048),
        ('pick', 'physood48'): range(8800000, 8800048),
        ('pick', 'confirm48'): range(9900000, 9900048),
    }
    seeds = list(seed_map[(a.task, a.suite)])

    m_cfpi = load_ms_cfpi(a.cfpi_dir / 'cfpi_jepa_best.pt', device)
    m_cfpi_dst = load_ms_cfpi(a.cfpi_dir / 'cfpi_distill_best.pt', device)
    m_aawr = load_ms_cfpi(a.cfpi_dir / 'aawr_best.pt', device) if (a.cfpi_dir / 'aawr_best.pt').exists() else None
    m_aux_sr = load_ms_cfpi(a.cfpi_dir / 'aux_sameres_best.pt', device) if (a.cfpi_dir / 'aux_sameres_best.pt').exists() else None

    specs = []
    if a.suite == 'confirm48':
        # Brand-new unseen confirmation: evaluate full baseline + CFPI comparison suite together!
        m_aux = _load_ms_cd_v1(a.v1_dir / 'aux_best.pt', device)
        m_cd1 = _load_ms_cd_v1(a.v1_dir / 'cd_jepa_best.pt', device)
        m_tcd = _load_ms_tcd(a.tcd_dir / 'tcd_jepa_best.pt', device)
        m_tcd_dst = _load_ms_tcd(a.tcd_dir / 'tcd_distill_best.pt', device)
        specs.extend([
            {'name': 'aux_m1', 'model': m_aux, 'kind': 'cd_fix'},
            {'name': 'dynaguide_m1', 'model': m_aux, 'donor': m_cd1, 'kind': 'dynaguide'},
            {'name': 'fwm_m1', 'model': m_aux, 'donor': m_cd1, 'kind': 'fwm'},
            {'name': 'ca3c_adapt', 'model': m_aux, 'donor': m_cd1, 'kind': 'ca3c'},
            {'name': 'bcp_adapt', 'model': m_tcd, 'kind': 'bcp'},
            {'name': 'cd_jepa_adapt', 'model': m_cd1, 'kind': 'cd_adapt'},
            {'name': 'tcd_adapt', 'model': m_tcd, 'kind': 'tcd_adapt'},
            {'name': 'tcd_distill', 'model': m_tcd_dst, 'kind': 'tcd_distill'},
        ])

    if m_aux_sr is not None:
        specs.append({'name': 'aux_sameres_m1', 'model': m_aux_sr, 'kind': 'aux_sameres'})
    if m_aawr is not None:
        specs.append({'name': 'aawr_flow', 'model': m_aawr, 'kind': 'aawr_flow'})
    specs.extend([
        {'name': 'cfpi_fix_m1', 'model': m_cfpi, 'kind': 'cfpi_fix'},
        {'name': 'cfpi_fix_noguide', 'model': m_cfpi, 'kind': 'cfpi_fix_noguide'},
        {'name': 'cfpi_noprobe', 'model': m_cfpi, 'kind': 'cfpi_noprobe'},
        {'name': 'cfpi_noprobe_noguide', 'model': m_cfpi, 'kind': 'cfpi_noprobe_noguide'},
        {'name': 'cfpi_probe_mask', 'model': m_cfpi, 'kind': 'cfpi_probe_mask'},
        {'name': 'cfpi_adapt', 'model': m_cfpi, 'kind': 'cfpi_adapt'},
        {'name': 'cfpi_adapt_noguide', 'model': m_cfpi, 'kind': 'cfpi_adapt_noguide'},
        {'name': 'cfpi_passive_belief', 'model': m_cfpi, 'kind': 'cfpi_passive_belief'},
        {'name': 'cfpi_uncapped_voi', 'model': m_cfpi, 'kind': 'cfpi_uncapped_voi'},
        {'name': 'cfpi_uncapped_passive', 'model': m_cfpi, 'kind': 'cfpi_uncapped_passive'},
        {'name': 'cfpi_distill', 'model': m_cfpi_dst, 'kind': 'cfpi_distill'},
    ])
    if a.methods:
        keep = set(a.methods)
        specs = [s for s in specs if s['name'] in keep]
    else:
        default_skip = {
            'cfpi_fix_noguide', 'cfpi_noprobe_noguide', 'cfpi_adapt_noguide',
            'cfpi_passive_belief', 'cfpi_uncapped_voi', 'cfpi_uncapped_passive',
        }
        specs = [s for s in specs if s['name'] not in default_skip]

    merged = {'task': a.task, 'suite': a.suite, 'material': a.material, 'exec_steps': a.exec_steps, 'conditions': {}}
    if a.merge_from is not None and a.merge_from.exists():
        merged = json.loads(a.merge_from.read_text(encoding='utf-8'))

    t0 = time.time()
    for cond in ('normal', 'recovery', 'hard_recovery'):
        res_c = eval_ms_cfpi_condition(
            a.task, seeds, cond, specs, device, material=a.material,
            batch_size=a.batch_size, steps=a.steps, exec_steps=a.exec_steps, tcd_scale=a.tcd_scale,
        )
        if cond in merged.get('conditions', {}):
            merged['conditions'][cond]['methods'].update(res_c['methods'])
        else:
            merged.setdefault('conditions', {})[cond] = res_c
        summary_s = ' | '.join(
            f"{k}:{v['success_at_end']}/{len(seeds)}(p={v['avg_probe_frac']:.2f},k={v['avg_exec_steps']:.2f})"
            for k, v in res_c['methods'].items()
        )
        print(f"[MS-CFPI {a.task}/{a.suite}/{a.material} e={a.exec_steps} {cond:13s}] {summary_s} ({time.time()-t0:.0f}s)", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(merged, indent=2), encoding='utf-8')
    print(f"[MS-CFPI] Saved -> {a.out}", flush=True)


if __name__ == '__main__':
    main()
