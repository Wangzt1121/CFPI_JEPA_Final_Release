"""Unified Dual-Platform Statistical Aggregator for `CFPI-JEPA`, `CFPI-Distill`, and Matched-Resource Baselines.

Aggregates strictly paired episode outcomes, 95% Wilson CIs, and exact two-sided binomial McNemar p-values across:
  1. RoboTwin 2.0 (`exp_rt_4task_cfpi/eval_results/`):
     - `all_400` (27 historical suites, 400 paired episodes across 27 methods)
     - `official_210` (13 official RoboTwin suites, 210 episodes)
     - `ind_ood_163` (Suite E 92 + Suite F 71 = 163 unseen hidden-physics & stamp OOD episodes)
     - `suite_g_80` (Brand-new unseen confirmation Suite G: 80 randomized episodes ep=200..219 from reset)
     - `combined_ood_243` (Suite E + Suite F + Suite G = 243 unseen physics OOD episodes)
     - Per-task breakdowns (`handover_block`, `stack_blocks_two`, `place_shoe`, `stamp_seal`) & `stamp_seal` zero-probe check
  2. ManiSkill3 (`exp_ms_2task_cfpi/`):
     - `standard_1440` (`StackCube` + `PickCube` across `Dev48`, `Indep48`, `Reserved48` at `exec=2,4` x 3 conditions)
     - `heldout_960` (`Indep48` + `Reserved48`, 960 held-out standard episodes)
     - `physood48_288` (`seeds 8800000..8800047`, `heavy_slip` + `light_slip`, 288 unseen physics OOD episodes)
     - `confirm48_288` (`seeds 9900000..9900047`, `ultra_heavy_slip` + `feather_slip`, 288 brand-new unseen episodes)
     - `combined_physood_576` (`PhysOOD48` + `Confirm48` = 576 unseen physics OOD episodes)
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
import json
import math
from pathlib import Path
import numpy as np


def wilson_ci95(k: int, n: int):
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)]


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    log2_m = m * math.log(0.5)
    acc = 0.0
    for i in range(k + 1):
        log_p = math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) + log2_m
        acc += math.exp(log_p)
    return float(min(1.0, 2.0 * acc))


def _paired_mcnemar_from_vectors(vec_by_method: dict, cand: str, refs: list):
    if cand not in vec_by_method:
        return {}
    res = {}
    for ref in refs:
        if ref == cand or ref not in vec_by_method:
            continue
        c_np = np.asarray(vec_by_method[cand], dtype=bool)
        r_np = np.asarray(vec_by_method[ref], dtype=bool)
        if len(c_np) != len(r_np) or len(c_np) == 0:
            continue
        n = len(c_np)
        rescued = int(np.sum(c_np & (~r_np)))
        damaged = int(np.sum((~c_np) & r_np))
        diff = (int(c_np.sum()) - int(r_np.sum())) / max(n, 1)
        d_vec = c_np.astype(np.float64) - r_np.astype(np.float64)
        se_pp = 100.0 * float(np.std(d_vec, ddof=1) / math.sqrt(max(n, 1))) if n > 1 else 0.0
        res[ref] = {
            'n': n,
            'cand_succ': int(c_np.sum()),
            'ref_succ': int(r_np.sum()),
            'diff_pp': round(100.0 * diff, 2),
            'ci95_pp': round(1.96 * se_pp, 2),
            'rescued': rescued,
            'damaged': damaged,
            'net': rescued - damaged,
            'p_mcnemar': round(exact_mcnemar_two_sided(rescued, damaged), 6),
        }
    return res


def aggregate_rt_group(suites: list, methods_order: list):
    if not suites:
        return {}, {}
    common = set(suites[0]['methods'].keys())
    for s in suites[1:]:
        common &= set(s['methods'].keys())
    ordered = [m for m in methods_order if m in common] + sorted(common - set(methods_order))

    out, vecs = {}, {}
    for m in ordered:
        succ = once = ext = n_tot = 0
        q_sum = k_sum = p_sum = 0.0
        eb_all = []
        for s in suites:
            md = s['methods'][m]
            eb = [bool(x) for x in md['end_by_source']]
            eb_all.extend(eb)
            n_s = len(eb)
            succ += int(sum(eb))
            once += int(md.get('success_once', sum(eb)))
            ext += int(md.get('success_at_end_ext', sum(eb)))
            n_tot += n_s
            q_sum += float(md.get('avg_queries', 0.0)) * n_s
            k_sum += float(md.get('avg_exec_wp', s['exec_wp'])) * n_s
            p_sum += float(md.get('avg_probe_frac', 0.0)) * n_s
        vecs[m] = eb_all
        out[m] = {
            'succ': succ,
            'once': once,
            'ext': ext,
            'n': n_tot,
            'rate_pct': round(100.0 * succ / max(n_tot, 1), 2),
            'ci95_pct': wilson_ci95(succ, n_tot),
            'avg_queries': round(q_sum / max(n_tot, 1), 2),
            'avg_k': round(k_sum / max(n_tot, 1), 2),
            'avg_probe_frac': round(p_sum / max(n_tot, 1), 4),
        }
    return out, vecs


def aggregate_ms_group(files: list, methods_order: list):
    if not files:
        return {}, {}
    cond_blocks = []
    for jf in files:
        ex_default = jf.get('exec_steps', 2)
        for cname in ('normal', 'recovery', 'hard_recovery'):
            if cname in jf.get('conditions', {}):
                cb = jf['conditions'][cname]
                cond_blocks.append((cb, ex_default))
    if not cond_blocks:
        return {}, {}

    common = set(cond_blocks[0][0]['methods'].keys())
    for cb, _ in cond_blocks[1:]:
        common &= set(cb['methods'].keys())
    ordered = [m for m in methods_order if m in common] + sorted(common - set(methods_order))

    out, vecs = {}, {}
    for m in ordered:
        succ = once = n_tot = 0
        q_sum = k_sum = p_sum = 0.0
        eb_all = []
        for cb, ex_def in cond_blocks:
            md = cb['methods'][m]
            eb = [bool(x) for x in md['end_by_source']]
            eb_all.extend(eb)
            n_s = len(eb)
            succ += int(sum(eb))
            once += int(md.get('success_once', sum(eb)))
            n_tot += n_s
            q_sum += float(md.get('avg_queries', 0.0)) * n_s
            k_sum += float(md.get('avg_exec_steps', ex_def)) * n_s
            p_sum += float(md.get('avg_probe_frac', 0.0)) * n_s
        vecs[m] = eb_all
        out[m] = {
            'succ': succ,
            'once': once,
            'n': n_tot,
            'rate_pct': round(100.0 * succ / max(n_tot, 1), 2),
            'ci95_pct': wilson_ci95(succ, n_tot),
            'avg_queries': round(q_sum / max(n_tot, 1), 2),
            'avg_k': round(k_sum / max(n_tot, 1), 2),
            'avg_probe_frac': round(p_sum / max(n_tot, 1), 4),
        }
    return out, vecs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rt-eval-dir', type=Path,
                   default=_pkg_cfg.MAIN_RESULTS_DIR / 'robotwin')
    p.add_argument('--ms-eval-dir', type=Path,
                   default=_pkg_cfg.MAIN_RESULTS_DIR / 'maniskill3')
    p.add_argument('--out', type=Path,
                   default=_pkg_cfg.MAIN_RESULTS_DIR / 'cfpi_unified_stats.json')
    a = p.parse_args()

    rt_order = [
        'dp3_mv_dino_m1', 'action_m1', 'aux_m1', 'aux_sameres_m1', 'aawr_flow',
        'direct_cd_m1', 'cd_masked_m1', 'dynaguide_m1', 'fwm_m1', 'ca3c_adapt', 'bcp_adapt',
        'cd_jepa_fix_m1', 'cd_jepa_adapt',
        'tcd_masked_m1', 'tcd_fix_m1', 'tcd_adapt', 'tcd_distill',
        'tcd_ci_fix_m1', 'tcd_ci_noprobe', 'tcd_ci_probe_mask', 'tcd_ci_adapt', 'tcd_ci_distill',
        'cfpi_masked_m1', 'cfpi_fix_m1', 'cfpi_noprobe', 'cfpi_probe_mask', 'cfpi_adapt', 'cfpi_distill',
    ]
    ms_order = [
        'dp3', 'action_m1', 'aux_m1', 'aux_sameres_m1', 'aawr_flow',
        'direct_m1', 'cd_masked_m1', 'dynaguide_m1', 'fwm_m1', 'ca3c_adapt', 'bcp_adapt',
        'cd_jepa_fix_m1', 'cd_jepa_adapt',
        'tcd_masked_m1', 'tcd_fix_m1', 'tcd_adapt', 'tcd_distill',
        'cfpi_fix_m1', 'cfpi_noprobe', 'cfpi_probe_mask', 'cfpi_adapt', 'cfpi_distill',
    ]

    # --- 1. RoboTwin 2.0 ---
    rt_all_files = []
    if a.rt_eval_dir.exists():
        for jf in sorted(a.rt_eval_dir.glob('*.json')):
            d = json.loads(jf.read_text(encoding='utf-8'))
            d['_fname'] = jf.stem
            rt_all_files.append(d)

    s_g = [s for s in rt_all_files if s['_fname'].startswith('suiteG_') or s.get('suite_g_unseen')]
    s_hist27 = [s for s in rt_all_files if s not in s_g]
    s_f = [s for s in s_hist27 if s['_fname'].startswith('suiteF_')]
    s_e = [s for s in s_hist27 if s['_fname'].startswith('suiteE_')]
    s_d = [s for s in s_hist27 if s['_fname'].startswith('suiteD_')]
    s_329 = [s for s in s_hist27 if not s['_fname'].startswith('suiteF_')]
    s_off210 = [s for s in s_329 if not s['_fname'].startswith('suiteE_') and s['task'] != 'stamp_seal']
    s_ind_ood_163 = s_e + s_f
    s_comb_ood_243 = s_e + s_f + s_g

    rt_400, v_400 = aggregate_rt_group(s_hist27, rt_order)
    rt_210, v_210 = aggregate_rt_group(s_off210, rt_order)
    rt_163, v_163 = aggregate_rt_group(s_ind_ood_163, rt_order)
    rt_e92, _ = aggregate_rt_group(s_e, rt_order)
    rt_f71, _ = aggregate_rt_group(s_f, rt_order)
    rt_d71, v_d71 = aggregate_rt_group(s_d, rt_order)
    rt_g80, v_g80 = aggregate_rt_group(s_g, rt_order)
    rt_243, v_243 = aggregate_rt_group(s_comb_ood_243, rt_order)

    by_task_400 = {
        t: aggregate_rt_group([s for s in s_hist27 if s['task'] == t], rt_order)[0]
        for t in ('handover_block', 'stack_blocks_two', 'place_shoe', 'stamp_seal')
    }
    by_task_ood163 = {
        t: aggregate_rt_group([s for s in s_ind_ood_163 if s['task'] == t], rt_order)[0]
        for t in ('handover_block', 'stack_blocks_two', 'place_shoe', 'stamp_seal')
    }
    by_task_g80 = {
        t: aggregate_rt_group([s for s in s_g if s['task'] == t], rt_order)[0]
        for t in ('handover_block', 'stack_blocks_two', 'place_shoe', 'stamp_seal')
    }
    per_suite_rt = {s['_fname']: aggregate_rt_group([s], rt_order)[0] for s in rt_all_files}

    # --- 2. ManiSkill3 ---
    ms_files = {}
    if a.ms_eval_dir.exists():
        for jf in sorted(a.ms_eval_dir.glob('eval_*.json')):
            ms_files[jf.stem] = json.loads(jf.read_text(encoding='utf-8'))

    std_10 = [v for k, v in ms_files.items() if k.startswith(('eval_dev48_', 'eval_indep48_', 'eval_res48_'))]
    held_6 = [v for k, v in ms_files.items() if k.startswith(('eval_indep48_', 'eval_res48_'))]
    held_e2_4 = [v for k, v in ms_files.items() if k.startswith(('eval_indep48_', 'eval_res48_')) and k.endswith('_exec2')]
    res_e2 = [v for k, v in ms_files.items() if k.startswith('eval_res48_')]
    pood_2 = [v for k, v in ms_files.items() if k.startswith('eval_physood48_')]
    conf_2 = [v for k, v in ms_files.items() if k.startswith('eval_confirm48_')]
    comb_pood_4 = pood_2 + conf_2

    ms_1440, vm_1440 = aggregate_ms_group(std_10, ms_order)
    ms_864, vm_864 = aggregate_ms_group(held_6, ms_order)
    ms_held_e2_576, _ = aggregate_ms_group(held_e2_4, ms_order)
    ms_res288, _ = aggregate_ms_group(res_e2, ms_order)
    ms_pood288, vm_pood288 = aggregate_ms_group(pood_2, ms_order)
    ms_conf288, vm_conf288 = aggregate_ms_group(conf_2, ms_order)
    ms_pood576, vm_pood576 = aggregate_ms_group(comb_pood_4, ms_order)

    ms_by_task_1440 = {
        t: aggregate_ms_group([v for k, v in ms_files.items() if f'_{t}_' in k and v in std_10], ms_order)[0]
        for t in ('stack', 'pick')
    }
    ms_by_task_pood576 = {
        t: aggregate_ms_group([v for k, v in ms_files.items() if f'_{t}_' in k and v in comb_pood_4], ms_order)[0]
        for t in ('stack', 'pick')
    }

    summary = {
        'robotwin': {
            'n_hist_suites': len(s_hist27),
            'n_suite_g': len(s_g),
            'all_400': rt_400,
            'official_210': rt_210,
            'ind_ood_163': rt_163,
            'suite_e_92': rt_e92,
            'suite_f_71': rt_f71,
            'suite_d_drop_71': rt_d71,
            'suite_g_unseen_80': rt_g80,
            'combined_ood_243': rt_243,
            'by_task_400': by_task_400,
            'by_task_ood_163': by_task_ood163,
            'by_task_suite_g_80': by_task_g80,
            'mcnemar_all400_cfpi_adapt': _paired_mcnemar_from_vectors(v_400, 'cfpi_adapt', rt_order),
            'mcnemar_all400_cfpi_distill': _paired_mcnemar_from_vectors(v_400, 'cfpi_distill', rt_order),
            'mcnemar_ood163_cfpi_adapt': _paired_mcnemar_from_vectors(v_163, 'cfpi_adapt', rt_order),
            'mcnemar_ood163_cfpi_distill': _paired_mcnemar_from_vectors(v_163, 'cfpi_distill', rt_order),
            'mcnemar_suite_g80_cfpi_adapt': _paired_mcnemar_from_vectors(v_g80, 'cfpi_adapt', rt_order),
            'mcnemar_suite_g80_cfpi_distill': _paired_mcnemar_from_vectors(v_g80, 'cfpi_distill', rt_order),
            'mcnemar_comb_ood243_cfpi_adapt': _paired_mcnemar_from_vectors(v_243, 'cfpi_adapt', rt_order),
            'mcnemar_comb_ood243_cfpi_distill': _paired_mcnemar_from_vectors(v_243, 'cfpi_distill', rt_order),
            'per_suite': per_suite_rt,
        },
        'maniskill3': {
            'n_files': len(ms_files),
            'standard_1440': ms_1440,
            'heldout_864': ms_864,
            'heldout_e2_576': ms_held_e2_576,
            'reserved_e2_288': ms_res288,
            'physood48_288': ms_pood288,
            'confirm48_unseen_288': ms_conf288,
            'combined_physood_576': ms_pood576,
            'by_task_standard_1440': ms_by_task_1440,
            'by_task_physood_576': ms_by_task_pood576,
            'mcnemar_std1440_cfpi_adapt': _paired_mcnemar_from_vectors(vm_1440, 'cfpi_adapt', ms_order),
            'mcnemar_std1440_cfpi_distill': _paired_mcnemar_from_vectors(vm_1440, 'cfpi_distill', ms_order),
            'mcnemar_pood288_cfpi_adapt': _paired_mcnemar_from_vectors(vm_pood288, 'cfpi_adapt', ms_order),
            'mcnemar_conf288_cfpi_adapt': _paired_mcnemar_from_vectors(vm_conf288, 'cfpi_adapt', ms_order),
            'mcnemar_comb_pood576_cfpi_adapt': _paired_mcnemar_from_vectors(vm_pood576, 'cfpi_adapt', ms_order),
            'mcnemar_comb_pood576_cfpi_distill': _paired_mcnemar_from_vectors(vm_pood576, 'cfpi_distill', ms_order),
        },
    }

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f"Saved unified CFPI dual-platform stats -> {a.out}", flush=True)

    for grp in ('all_400', 'official_210', 'ind_ood_163', 'suite_g_unseen_80', 'combined_ood_243'):
        if not summary['robotwin'][grp]:
            continue
        print(f"\n=== RoboTwin: {grp} ===")
        for m, st in summary['robotwin'][grp].items():
            if m in ('aux_m1', 'aux_sameres_m1', 'aawr_flow', 'dynaguide_m1', 'fwm_m1', 'ca3c_adapt',
                     'bcp_adapt', 'cd_jepa_adapt', 'tcd_adapt', 'tcd_ci_adapt', 'tcd_ci_distill',
                     'cfpi_fix_m1', 'cfpi_noprobe', 'cfpi_probe_mask', 'cfpi_adapt', 'cfpi_distill'):
                print(f"  {m:18s}: {st['succ']:3d}/{st['n']:3d} ({st['rate_pct']:5.2f}%) "
                      f"CI={st['ci95_pct']} | k={st['avg_k']:.2f} prb={st['avg_probe_frac']:.3f} q={st['avg_queries']:.1f}")

    for grp in ('standard_1440', 'heldout_864', 'heldout_e2_576', 'physood48_288', 'confirm48_unseen_288', 'combined_physood_576'):
        if not summary['maniskill3'][grp]:
            continue
        print(f"\n=== ManiSkill3: {grp} ===")
        for m, st in summary['maniskill3'][grp].items():
            if m in ('aux_m1', 'aux_sameres_m1', 'aawr_flow', 'dynaguide_m1', 'fwm_m1', 'ca3c_adapt',
                     'bcp_adapt', 'cd_jepa_adapt', 'tcd_adapt', 'tcd_distill',
                     'cfpi_fix_m1', 'cfpi_noprobe', 'cfpi_probe_mask', 'cfpi_adapt', 'cfpi_distill'):
                print(f"  {m:18s}: {st['succ']:4d}/{st['n']:4d} ({st['rate_pct']:5.2f}%) "
                      f"CI={st['ci95_pct']} | k={st['avg_k']:.2f} prb={st['avg_probe_frac']:.3f} q={st['avg_queries']:.1f}")


if __name__ == '__main__':
    main()
