"""Unified 2-Task ManiSkill3 Closed-Loop Evaluator for `TCD-JEPA`, `TCD-Distill`, `BCP` (2026), & Baselines.

Supports:
  1. Standard 1,440-ep 2-task benchmark (`Dev48`, `Indep48`, `Reserved48` at `exec=2` & `exec=4`),
     merging seamlessly with verified `CD-JEPA v1` & SOTA baseline JSONs on the exact same seeds!
  2. Held-out Hidden-Physics OOD Confirmation (`--material heavy_slip` / `light_slip` on `PhysOOD48`,
     seeds `8800000..8800047`), evaluating ALL methods (`aux_m1`, `dynaguide_m1`, `fwm_m1`,
     `ca3c_adapt`, `bcp_adapt`, `cd_jepa_adapt`, `tcd_masked_m1`, `tcd_fix_m1`, `tcd_adapt`, `tcd_distill`)
     under unseen low-friction + heavy/light mass!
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

from cd_jepa import CDJEPAManiSkillPolicy
from dataset_ms import TASK_MAP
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
from tcd_jepa import TCDJEPAManiSkillPolicy

MS_OOD_MATERIALS = {
    'native': (1.00, 0.85),
    'heavy_slip': (2.00, 0.16),
    'light_slip': (0.50, 0.16),
}


def _apply_ms_ood_material(env, task: str, material: str, seeds: list):
    b = env.unwrapped
    if material == 'native':
        env.reset(seed=list(map(int, seeds)))
        return
    import sapien.physx as physx
    scale, mu_phys = MS_OOD_MATERIALS[material]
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
def _run_prefix_mat(task: str, seeds: list, dp, material: str, *, perturb_fn=perturb, perturb_steps=(12, 13)):
    env = make_env(task, len(seeds))
    _apply_ms_ood_material(env, task, material, seeds)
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


def _load_ms_cd_v1(ckpt_path: Path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = CDJEPAManiSkillPolicy(mode=ck['mode'], dim=320, depth=6, horizon=12, num_horizons=4).to(device)
    m.load_state_dict(ck['weights'])
    if m.world is not None:
        m.wm_frozen = True
    m.eval()
    return m


def _load_ms_tcd(ckpt_path: Path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = TCDJEPAManiSkillPolicy(dim=320, depth=6, horizon=12, num_horizons=4).to(device)
    m.load_state_dict(ck['weights'])
    m.wm_frozen = True
    m.eval()
    return m


def eval_ms_tcd_condition(task: str, seeds, condition: str, specs: list, device,
                          material: str = 'native', batch_size: int = 16,
                          steps: int = 12, exec_steps: int = 2, tcd_scale: float = 0.22):
    dp = load_dp3(task) if (condition != 'normal' or any(s['kind'] == 'dp3' for s in specs)) else None
    results = {
        s['name']: {'once': [], 'end': [], 'queries': [], 'mean_k': [], 'probe_frac': [], 'dv_norm': []}
        for s in specs
    }
    tid_val = TASK_MAP[task]

    for off in range(0, len(seeds), batch_size):
        b_seeds = [int(s) for s in seeds[off:off + batch_size]]
        B = len(b_seeds)
        if condition == 'normal':
            env = make_env(task, B)
            _apply_ms_ood_material(env, task, material, b_seeds)
            saved, hist0, start_t = None, None, 0
        elif condition == 'recovery':
            env, saved, hist0 = _run_prefix_mat(task, b_seeds, dp, material, perturb_fn=perturb, perturb_steps=(12, 13))
            start_t = TAKEOVER
        elif condition == 'hard_recovery':
            env, saved, hist0 = _run_prefix_mat(task, b_seeds, dp, material, perturb_fn=perturb_hard, perturb_steps=(12, 13, 14))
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
                        st_t = torch.from_numpy(
                            np.concatenate([obs['prop'][kp], obs['goal'][kp], obs['prev'][kp]], axis=-1)
                        ).to(device)
                        obs_tup = (pc_t, st_t)
                        tid_sub = task_id[kp_t]
                        dt_sub = cur_dt_vec[kp_t]
                        gen = torch.Generator(device=device).manual_seed(777000 + b_seeds[0] * 31 + t * 17)
                        kind = sp['kind']
                        prb_sub = np.zeros(len(kp), dtype=np.float32)

                        if kind in ('tcd_masked', 'tcd_fix', 'tcd_adapt', 'tcd_distill'):
                            is_msk = (kind == 'tcd_masked')
                            is_adp = kind in ('tcd_adapt', 'tcd_distill')
                            is_dst = (kind == 'tcd_distill')
                            dt_tcd = torch.full((len(kp),), 0.50, dtype=torch.float32, device=device) if is_adp else dt_sub
                            sub_carry = None
                            if (belief_carry is not None) and (not is_msk):
                                sub_carry = {k: v[kp_t] for k, v in belief_carry.items()}
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, inf = sp['model'].sample_tcd_jepa(
                                    obs_tup, tid_sub, dt_tcd, steps=steps, mask_jepa=is_msk,
                                    adaptive_horizon=is_adp, distilled=is_dst, fixed_k=exec_steps,
                                    belief_carry=sub_carry, tcd_scale=tcd_scale, generator=gen,
                                )
                            if (not is_msk) and ('belief_carry' in inf):
                                new_c = inf['belief_carry']
                                if belief_carry is None:
                                    belief_carry = new_c
                                else:
                                    for ck_k, ck_v in new_c.items():
                                        belief_carry[ck_k][kp_t] = ck_v.to(belief_carry[ck_k].dtype)
                            ks_sub = inf['k_star'].cpu().numpy() if is_adp else np.full(len(kp), exec_steps, dtype=np.int32)
                            if 'probe_star' in inf:
                                prb_sub = inf['probe_star'].float().cpu().numpy()
                            if 'dv_norm_mean' in inf:
                                dv_list.append(inf['dv_norm_mean'])
                        elif kind == 'bcp':
                            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, binf = sp['model'].sample_bcp(obs_tup, tid_sub, dt_sub, steps=steps, generator=gen)
                            ks_sub = binf['k_star'].cpu().numpy()
                        elif kind in ('cd_fix', 'cd_masked', 'cd_adapt'):
                            is_msk = (kind == 'cd_masked')
                            is_adp = (kind == 'cd_adapt')
                            sub_carry = None
                            if (belief_carry is not None) and (not is_msk):
                                sub_carry = {k: v[kp_t] for k, v in belief_carry.items()}
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, inf = sp['model'].sample_cd_jepa(
                                    obs_tup, tid_sub, dt_sub, steps=steps, mask_jepa=is_msk,
                                    belief_carry=sub_carry, adaptive_horizon=is_adp, generator=gen,
                                )
                            if (not is_msk) and ('belief_carry' in inf):
                                new_c = inf['belief_carry']
                                if belief_carry is None:
                                    belief_carry = new_c
                                else:
                                    for ck_k, ck_v in new_c.items():
                                        belief_carry[ck_k][kp_t] = ck_v.to(belief_carry[ck_k].dtype)
                            ks_sub = inf['k_star'].cpu().numpy() if is_adp else np.full(len(kp), exec_steps, dtype=np.int32)
                        elif kind == 'dynaguide':
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, _ = sp['model'].sample_dynaguide(
                                    obs_tup, sp['donor'], tid_sub, dt_sub, steps=steps, dg_scale=0.20, generator=gen
                                )
                            ks_sub = np.full(len(kp), exec_steps, dtype=np.int32)
                        elif kind == 'fwm':
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, finf = sp['model'].sample_fwm(
                                    obs_tup, sp['donor'], tid_sub, dt_sub, steps=steps, fwm_scale=0.22,
                                    fwm_state=fwm_state, generator=gen,
                                )
                            fwm_state = finf.get('fwm_state')
                            ks_sub = np.full(len(kp), exec_steps, dtype=np.int32)
                        elif kind == 'ca3c':
                            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                                chk_s, cinf = sp['model'].sample_ca3c(
                                    obs_tup, sp['donor'], tid_sub, dt_sub, steps=steps, num_samples=4, generator=gen
                                )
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
            'avg_dv_norm': round(float(np.mean(results[nm]['dv_norm'])) if results[nm]['dv_norm'] else 0.0, 4),
            'end_by_source': end.tolist(),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tcd-dir', type=Path, required=True)
    p.add_argument('--v1-dir', type=Path,
                   default=Path('models/maniskill3'))
    p.add_argument('--from-ref-json', type=Path, default=None)
    p.add_argument('--task', choices=('stack', 'pick'), default=None)
    p.add_argument('--seed-start', type=int, default=None)
    p.add_argument('--count', type=int, default=48)
    p.add_argument('--exec-steps', type=int, default=2)
    p.add_argument('--material', choices=('native', 'heavy_slip', 'light_slip'), default='native')
    p.add_argument('--tcd-scale', type=float, default=0.15)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--methods', nargs='*', default=None)
    p.add_argument('--merge-from', type=Path, default=None)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.from_ref_json is not None and a.from_ref_json.exists():
        ref_meta = json.loads(a.from_ref_json.read_text(encoding='utf-8'))
        a.task = ref_meta['task']
        a.seed_start = int(ref_meta['seed_start'])
        a.count = int(ref_meta['count'])
        a.exec_steps = int(ref_meta['exec_steps'])
        if a.merge_from is None:
            a.merge_from = a.from_ref_json

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m_tcd = _load_ms_tcd(a.tcd_dir / 'tcd_jepa_best.pt', device)
    m_dist = _load_ms_tcd(a.tcd_dir / 'tcd_distill_best.pt', device) if (a.tcd_dir / 'tcd_distill_best.pt').exists() else None

    specs = [
        {'name': 'bcp_adapt', 'kind': 'bcp', 'model': m_tcd},
        {'name': 'tcd_masked_m1', 'kind': 'tcd_masked', 'model': m_tcd},
        {'name': 'tcd_fix_m1', 'kind': 'tcd_fix', 'model': m_tcd},
        {'name': 'tcd_adapt', 'kind': 'tcd_adapt', 'model': m_tcd},
    ]
    if m_dist is not None:
        specs.append({'name': 'tcd_distill', 'kind': 'tcd_distill', 'model': m_dist})

    # Load v1 / baseline models only when explicitly requested (e.g., for brand-new `PhysOOD48`!)
    want_v1 = (a.methods is not None) and any(
        x in a.methods for x in ('aux_m1', 'dynaguide_m1', 'fwm_m1', 'ca3c_adapt', 'cd_jepa_adapt')
    )
    if want_v1:
        m_aux = _load_ms_cd_v1(a.v1_dir / 'aux_best.pt', device)
        m_cd1 = _load_ms_cd_v1(a.v1_dir / 'cd_jepa_best.pt', device)
        specs = [
            {'name': 'aux_m1', 'kind': 'cd_fix', 'model': m_aux},
            {'name': 'dynaguide_m1', 'kind': 'dynaguide', 'model': m_aux, 'donor': m_cd1},
            {'name': 'fwm_m1', 'kind': 'fwm', 'model': m_aux, 'donor': m_cd1},
            {'name': 'ca3c_adapt', 'kind': 'ca3c', 'model': m_aux, 'donor': m_cd1},
            {'name': 'cd_jepa_adapt', 'kind': 'cd_adapt', 'model': m_cd1},
        ] + specs

    if a.methods:
        keep = set(a.methods)
        specs = [s for s in specs if s['name'] in keep]

    seeds = list(range(a.seed_start, a.seed_start + a.count))
    t0 = time.time()
    cond_outs = {}
    for c in ('normal', 'recovery', 'hard_recovery'):
        cond_outs[c] = eval_ms_tcd_condition(
            a.task, seeds, c, specs, device, material=a.material,
            batch_size=a.batch_size, exec_steps=a.exec_steps, tcd_scale=a.tcd_scale,
        )

    if a.merge_from is not None and a.merge_from.exists():
        prev_d = json.loads(a.merge_from.read_text(encoding='utf-8'))
        for c in cond_outs:
            for m_k, m_v in prev_d['conditions'][c]['methods'].items():
                if m_k not in cond_outs[c]['methods']:
                    cond_outs[c]['methods'][m_k] = m_v

    order_names = [
        'frozen_dp3', 'action_m1', 'aux_m1', 'dynaguide_m1', 'fwm_m1', 'ca3c_adapt',
        'bcp_adapt', 'direct_cd_m1', 'cd_masked_m1', 'cd_jepa_fix_m1', 'cd_jepa_adapt',
        'tcd_masked_m1', 'tcd_fix_m1', 'tcd_adapt', 'tcd_distill',
    ]
    print(f"\n=== [MS-TCD {a.task} mat={a.material} seeds={a.seed_start}..+{a.count} exec={a.exec_steps}] ({time.time()-t0:.0f}s) ===", flush=True)
    for nm in order_names:
        if nm not in cond_outs['normal']['methods']:
            continue
        tot = sum(cond_outs[c]['methods'][nm]['success_at_end'] for c in cond_outs)
        ntot = 3 * a.count
        c_str = " ".join(f"{c[:3]}={cond_outs[c]['methods'][nm]['success_at_end']}/{a.count}" for c in cond_outs)
        avg_k = np.mean([cond_outs[c]['methods'][nm]['avg_exec_steps'] for c in cond_outs])
        prb_f = np.mean([cond_outs[c]['methods'][nm].get('avg_probe_frac', 0.0) for c in cond_outs])
        print(f"  {nm:16s}: {tot:3d}/{ntot} ({100*tot/ntot:5.1f}%) [{c_str}] k_avg={avg_k:.2f} prb={prb_f:.2f}", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({
        'version': 'ms_tcd_jepa_v1', 'task': a.task, 'material': a.material,
        'seed_start': a.seed_start, 'count': a.count, 'exec_steps': a.exec_steps,
        'conditions': cond_outs,
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
