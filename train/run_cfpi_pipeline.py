"""Reproducible Experiment Pipeline Runner for `CFPI-JEPA`, `CFPI-Distill`, and Matched-Resource Baselines."""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = _pkg_cfg.PACKAGE_ROOT
SRC = ROOT / 'train'
OUT_BASE = ROOT / 'outputs' / 'cfpi_exp_20261124'
RT_OUT = OUT_BASE / 'exp_rt_4task_cfpi'
MS_OUT = OUT_BASE / 'exp_ms_2task_cfpi'
RT_REF = OUT_BASE / 'exp_rt_4task_tcd_ci' / 'eval_results'
MS_REF = OUT_BASE / 'exp_ms_2task_tcd'


def _run(args_list: list):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(SRC)
    cmd = [sys.executable, '-u'] + [str(x) for x in args_list]
    print(f"\n>>> [PIPELINE] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True,
                   choices=('rt_cfpi_dev', 'rt_cfpi_v2_and_baselines', 'rt_cfpi_v3_lock', 'rt_cfpi_v4_lock', 'rt_baselines', 'ms_all_train', 'full_eval_rt', 'full_eval_ms'))
    p.add_argument('--workers', type=int, default=14)
    p.add_argument('--tcd-scale-rt', type=float, default=0.07)
    p.add_argument('--tcd-scale-ms', type=float, default=0.14)
    a = p.parse_args()

    if a.phase == 'rt_cfpi_v4_lock':
        w_ckpt = RT_OUT / 'cfpi_world_stage1.pt'
        rec_ckpt = RT_OUT / 'cfpi_rec_stage2b.pt'
        cur_best = RT_OUT / 'cfpi_jepa_best.pt'
        if (not rec_ckpt.exists()) and cur_best.exists():
            shutil.copy2(cur_best, rec_ckpt)
            print(f"[PIPELINE] Backed up Stage-2B rec_branch checkpoint -> {rec_ckpt}", flush=True)
        _run([
            SRC / 'train_rt_cfpi_jepa.py', '--mode', 'cfpi',
            '--policy-steps', 4500, '--distill-steps', 2200,
            '--resume-world-ckpt', w_ckpt, '--resume-rec-ckpt', rec_ckpt, '--out', RT_OUT,
        ])
        dev_suites = [
            'suiteA_stamp_dev_e2',
            'suiteD_stamp_dev_f45',
            'suiteA_shoe_dev_e2',
            'suiteA_stack_dev_e2',
            'suiteD_stack_dev_f45',
            'suiteD_handover_dev_f45',
            'suiteE_handover_ood_heavyslip_e3',
        ]
        for s in dev_suites:
            _run([
                SRC / 'eval_rt_cfpi_jepa.py',
                '--cfpi-dir', RT_OUT,
                '--from-ref-json', RT_REF / f'{s}.json',
                '--methods', 'aux_sameres_m1', 'aawr_flow', 'cfpi_fix_m1', 'cfpi_noprobe', 'cfpi_probe_mask', 'cfpi_adapt', 'cfpi_distill',
                '--tcd-scale', a.tcd_scale_rt,
                '--base-switch-cost', 0.018,
                '--workers', a.workers,
                '--out', RT_OUT / 'dev_check_v4' / f'{s}.json',
            ])
        return

    if a.phase == 'rt_cfpi_v3_lock':
        w_ckpt = RT_OUT / 'cfpi_world_stage1.pt'
        _run([
            SRC / 'train_rt_cfpi_jepa.py', '--mode', 'cfpi',
            '--policy-steps', 5500, '--resume-world-ckpt', w_ckpt, '--out', RT_OUT,
        ])
        _run([
            SRC / 'train_rt_cfpi_jepa.py', '--mode', 'aawr',
            '--policy-steps', 4500, '--out', RT_OUT,
        ])
        dev_suites = [
            'suiteA_stamp_dev_e2',
            'suiteA_shoe_dev_e2',
            'suiteA_stack_dev_e2',
            'suiteD_handover_dev_f45',
            'suiteE_handover_ood_heavyslip_e3',
        ]
        for s in dev_suites:
            _run([
                SRC / 'eval_rt_cfpi_jepa.py',
                '--cfpi-dir', RT_OUT,
                '--from-ref-json', RT_REF / f'{s}.json',
                '--methods', 'aux_sameres_m1', 'aawr_flow', 'cfpi_fix_m1', 'cfpi_noprobe', 'cfpi_probe_mask', 'cfpi_adapt', 'cfpi_distill',
                '--tcd-scale', a.tcd_scale_rt,
                '--base-switch-cost', 0.018,
                '--workers', a.workers,
                '--out', RT_OUT / 'dev_check_v3' / f'{s}.json',
            ])
        return

    if a.phase == 'rt_cfpi_v2_and_baselines':
        w_ckpt = RT_OUT / 'cfpi_world_stage1.pt'
        src_ckpt = RT_OUT / 'cfpi_jepa_best.pt'
        if (not w_ckpt.exists()) and src_ckpt.exists():
            shutil.copy2(src_ckpt, w_ckpt)
            print(f"[PIPELINE] Backed up Stage-1 world checkpoint -> {w_ckpt}", flush=True)
        _run([SRC / 'collect_rt_cfpi_data.py', '--collect-settled-v2', '--workers', 12])
        _run([
            SRC / 'train_rt_cfpi_jepa.py', '--mode', 'cfpi',
            '--resume-world-ckpt', w_ckpt, '--out', RT_OUT,
        ])
        _run([SRC / 'train_rt_cfpi_jepa.py', '--mode', 'aawr', '--out', RT_OUT])
        _run([SRC / 'train_rt_cfpi_jepa.py', '--mode', 'aux_sameres', '--out', RT_OUT])
        dev_suites = [
            'suiteA_stamp_dev_e2',
            'suiteA_shoe_dev_e2',
            'suiteA_stack_dev_e2',
            'suiteD_handover_dev_f45',
            'suiteE_handover_ood_heavyslip_e3',
        ]
        for s in dev_suites:
            _run([
                SRC / 'eval_rt_cfpi_jepa.py',
                '--cfpi-dir', RT_OUT,
                '--from-ref-json', RT_REF / f'{s}.json',
                '--methods', 'aux_sameres_m1', 'aawr_flow', 'cfpi_fix_m1', 'cfpi_noprobe', 'cfpi_probe_mask', 'cfpi_adapt', 'cfpi_distill',
                '--tcd-scale', a.tcd_scale_rt,
                '--workers', a.workers,
                '--out', RT_OUT / 'dev_check_v2' / f'{s}.json',
            ])
        return

    if a.phase == 'rt_cfpi_dev':
        _run([SRC / 'collect_rt_cfpi_data.py', '--relabel-probe-only', '--workers', 12])
        _run([SRC / 'train_rt_cfpi_jepa.py', '--mode', 'cfpi', '--out', RT_OUT])
        dev_suites = [
            'suiteA_stamp_dev_e2',
            'suiteA_shoe_dev_e2',
            'suiteA_stack_dev_e2',
            'suiteD_handover_dev_f45',
            'suiteE_handover_ood_heavyslip_e3',
        ]
        for s in dev_suites:
            _run([
                SRC / 'eval_rt_cfpi_jepa.py',
                '--cfpi-dir', RT_OUT,
                '--from-ref-json', RT_REF / f'{s}.json',
                '--methods', 'cfpi_fix_m1', 'cfpi_noprobe', 'cfpi_probe_mask', 'cfpi_adapt', 'cfpi_distill',
                '--tcd-scale', a.tcd_scale_rt,
                '--workers', a.workers,
                '--out', RT_OUT / 'dev_check' / f'{s}.json',
            ])

    elif a.phase == 'rt_baselines':
        _run([SRC / 'train_rt_cfpi_jepa.py', '--mode', 'aawr', '--out', RT_OUT])
        _run([SRC / 'train_rt_cfpi_jepa.py', '--mode', 'aux_sameres', '--out', RT_OUT])

    elif a.phase == 'ms_all_train':
        MS_OUT.mkdir(parents=True, exist_ok=True)
        lock_fp = (MS_OUT / '.ms_train.lock').open('w')
        pass
        try:
            train_jobs = []
            if not (MS_OUT / 'cfpi_history.json').exists():
                train_jobs.append([SRC / 'train_ms_cfpi_jepa.py', '--mode', 'cfpi', '--batch-size', 96, '--out', MS_OUT])
            if not (MS_OUT / 'aawr_history.json').exists():
                train_jobs.append([SRC / 'train_ms_cfpi_jepa.py', '--mode', 'aawr', '--batch-size', 96, '--out', MS_OUT])
            if not (MS_OUT / 'aux_sameres_history.json').exists():
                train_jobs.append([SRC / 'train_ms_cfpi_jepa.py', '--mode', 'aux_sameres', '--batch-size', 96, '--out', MS_OUT])
            if train_jobs:
                print(f"[PIPELINE] Launching {len(train_jobs)} concurrent ManiSkill3 GPU training streams (B=96, GPU-preloaded pools)!", flush=True)
                with ThreadPoolExecutor(max_workers=len(train_jobs)) as ex:
                    futs = [ex.submit(_run, jb) for jb in train_jobs]
                    for ft in as_completed(futs):
                        ft.result()
            else:
                print("[PIPELINE] All 3 ManiSkill3 checkpoints already trained; checking Dev48!", flush=True)
            dev_jobs = []
            for task in ('stack', 'pick'):
                out_dev = MS_OUT / 'dev_check' / f'eval_{task}_dev48_e2.json'
                if not out_dev.exists():
                    dev_jobs.append([
                        SRC / 'eval_ms_cfpi_jepa.py',
                        '--cfpi-dir', MS_OUT,
                        '--task', task,
                        '--suite', 'dev48',
                        '--material', 'native',
                        '--exec-steps', 2,
                        '--batch-size', 48,
                        '--tcd-scale', a.tcd_scale_ms,
                        '--merge-from', MS_REF / f'eval_{task}_dev48_e2.json',
                        '--out', out_dev,
                    ])
            if dev_jobs:
                with ThreadPoolExecutor(max_workers=len(dev_jobs)) as ex:
                    futs = [ex.submit(_run, jb) for jb in dev_jobs]
                    for ft in as_completed(futs):
                        ft.result()
        finally:
            pass
            lock_fp.close()

    elif a.phase == 'full_eval_rt':
        eval_dir = RT_OUT / 'eval_results'
        eval_dir.mkdir(parents=True, exist_ok=True)
        for ref_fp in sorted(RT_REF.glob('*.json')):
            out_fp = eval_dir / ref_fp.name
            if out_fp.exists():
                print(f"[PIPELINE] Already evaluated -> {out_fp.name}, skipping!", flush=True)
                continue
            _run([
                SRC / 'eval_rt_cfpi_jepa.py',
                '--cfpi-dir', RT_OUT,
                '--from-ref-json', ref_fp,
                '--tcd-scale', a.tcd_scale_rt,
                '--base-switch-cost', 0.009,
                '--batch-ep', 3,
                '--workers', a.workers,
                '--out', out_fp,
            ])
        # Brand-new Independent Confirmation `Suite G` (80 unseen randomized episodes ep=200..219 from reset!)
        suite_g_specs = [
            ('suiteG_handover_unseen_ultraheavyslip_e2', 'handover_block', 'ultra_heavy_slip'),
            ('suiteG_stack_unseen_ultraheavyslip_e2', 'stack_blocks_two', 'ultra_heavy_slip'),
            ('suiteG_shoe_unseen_featherslip_e2', 'place_shoe', 'feather_slip'),
            ('suiteG_stamp_unseen_featherslip_e2', 'stamp_seal', 'feather_slip'),
        ]
        suite_g_methods = [
            'aux_m1', 'aux_sameres_m1', 'aawr_flow', 'dynaguide_m1', 'fwm_m1', 'ca3c_adapt',
            'bcp_adapt', 'tcd_ci_adapt', 'tcd_ci_distill',
            'cfpi_noprobe', 'cfpi_probe_mask', 'cfpi_adapt', 'cfpi_distill',
        ]
        for s_name, t_name, mat_name in suite_g_specs:
            out_g = eval_dir / f'{s_name}.json'
            if out_g.exists():
                print(f"[PIPELINE] Already evaluated Suite G -> {out_g.name}, skipping!", flush=True)
                continue
            _run([
                SRC / 'eval_rt_cfpi_jepa.py',
                '--cfpi-dir', RT_OUT,
                '--suite-g-unseen',
                '--task', t_name,
                '--split', 'independent',
                '--material', mat_name,
                '--max-eps', 20,
                '--exec-wp', 2,
                '--extra-ticks', 240,
                '--tcd-scale', a.tcd_scale_rt,
                '--base-switch-cost', 0.009,
                '--batch-ep', 3,
                '--methods', *suite_g_methods,
                '--workers', a.workers,
                '--out', out_g,
            ])

    elif a.phase == 'full_eval_ms':
        MS_OUT.mkdir(parents=True, exist_ok=True)
        ms_jobs = []
        # 1. Official 1,440-ep 2-task benchmark (10 suites x 144 eps = 1,440 eps, matching exp_ms_2task_tcd 1:1!)
        std_specs = [
            ('stack', 'dev48', 'dev48', 2),
            ('stack', 'dev48', 'dev48', 4),
            ('pick', 'dev48', 'dev48', 2),
            ('pick', 'dev48', 'dev48', 4),
            ('stack', 'indep48', 'indep48', 2),
            ('stack', 'indep48', 'indep48', 4),
            ('pick', 'indep48', 'indep48', 2),
            ('pick', 'indep48', 'indep48', 4),
            ('stack', 'reserved48', 'res48', 2),
            ('pick', 'reserved48', 'res48', 2),
        ]
        for task, suite_arg, s_short, ex in std_specs:
            fname = f'eval_{s_short}_{task}_exec{ex}.json'
            if (MS_OUT / fname).exists():
                print(f"[PIPELINE] Already evaluated MS -> {fname}, skipping!", flush=True)
                continue
            ms_jobs.append([
                SRC / 'eval_ms_cfpi_jepa.py',
                '--cfpi-dir', MS_OUT,
                '--task', task,
                '--suite', suite_arg,
                '--material', 'native',
                '--exec-steps', ex,
                '--batch-size', 48,
                '--tcd-scale', a.tcd_scale_ms,
                '--merge-from', MS_REF / fname,
                '--out', MS_OUT / fname,
            ])
        # 2. Held-out 288-ep PhysOOD48
        for task, mat, m_short in (('stack', 'heavy_slip', 'heavyslip'), ('pick', 'light_slip', 'lightslip')):
            fname = f'eval_physood48_{task}_{m_short}_exec2.json'
            ms_jobs.append([
                SRC / 'eval_ms_cfpi_jepa.py',
                '--cfpi-dir', MS_OUT,
                '--task', task,
                '--suite', 'physood48',
                '--material', mat,
                '--exec-steps', 2,
                '--batch-size', 48,
                '--tcd-scale', a.tcd_scale_ms,
                '--merge-from', MS_REF / fname,
                '--out', MS_OUT / fname,
            ])
        # 3. Brand-new Unseen 288-ep PhysOOD-Confirm48 (`seeds 9900000..9900047`)
        for task, mat, m_short in (('stack', 'ultra_heavy_slip', 'ultraheavyslip'), ('pick', 'feather_slip', 'featherslip')):
            fname = f'eval_confirm48_{task}_{m_short}_exec2.json'
            ms_jobs.append([
                SRC / 'eval_ms_cfpi_jepa.py',
                '--cfpi-dir', MS_OUT,
                '--task', task,
                '--suite', 'confirm48',
                '--material', mat,
                '--exec-steps', 2,
                '--batch-size', 48,
                '--tcd-scale', a.tcd_scale_ms,
                '--out', MS_OUT / fname,
            ])
        # Run 3 vectorized B=48 GPU evaluation streams in parallel on the 48GB RTX 4090 (zero OOM)!
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(_run, jb) for jb in ms_jobs]
            for ft in as_completed(futs):
                ft.result()


if __name__ == '__main__':
    main()
