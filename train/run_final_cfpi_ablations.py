"""Isolated Zero-Retraining Final Mechanism Verification Runner for `CFPI-JEPA`.

Strictly preserves all frozen checkpoints and historical evaluation JSONs (`read-only` via `--merge-from`),
writing all new mechanism-ablation JSONs exclusively to:
  - `logs/results/ablation/maniskill3/`
  - `logs/results/ablation/robotwin/`
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
import time

ROOT = _pkg_cfg.PACKAGE_ROOT
OUT_BASE = ROOT / 'logs/results'
MS_CFPI_DIR = OUT_BASE / 'exp_ms_2task_cfpi'
RT_CFPI_DIR = OUT_BASE / 'exp_rt_4task_cfpi'
FINAL_ABL_DIR = OUT_BASE / 'exp_cfpi_final_ablation'

MS_ABLATION_METHODS = [
    'cfpi_fix_noguide',
    'cfpi_noprobe_noguide',
    'cfpi_adapt_noguide',
    'cfpi_passive_belief',
    'cfpi_uncapped_voi',
    'cfpi_uncapped_passive',
]

MS_JOBS = [
    # Unseen Confirmation OOD (288 eps)
    ('eval_confirm48_pick_featherslip_exec2.json', 'pick', 'confirm48', 'feather_slip', 2),
    ('eval_confirm48_stack_ultraheavyslip_exec2.json', 'stack', 'confirm48', 'ultra_heavy_slip', 2),
    # Held-Out PhysOOD48 (288 eps)
    ('eval_physood48_pick_lightslip_exec2.json', 'pick', 'physood48', 'light_slip', 2),
    ('eval_physood48_stack_heavyslip_exec2.json', 'stack', 'physood48', 'heavy_slip', 2),
    # Held-Out Native exec=2 (576 eps: Indep48 + Reserved48)
    ('eval_indep48_pick_exec2.json', 'pick', 'indep48', 'native', 2),
    ('eval_indep48_stack_exec2.json', 'stack', 'indep48', 'native', 2),
    ('eval_res48_pick_exec2.json', 'pick', 'reserved48', 'native', 2),
    ('eval_res48_stack_exec2.json', 'stack', 'reserved48', 'native', 2),
    # Dev48 exec=2 (288 eps)
    ('eval_dev48_pick_exec2.json', 'pick', 'dev48', 'native', 2),
    ('eval_dev48_stack_exec2.json', 'stack', 'dev48', 'native', 2),
    # Standard exec=4 suites (576 eps -> completes full 1,440 Standard & 2,016 All-MS)
    ('eval_indep48_pick_exec4.json', 'pick', 'indep48', 'native', 4),
    ('eval_indep48_stack_exec4.json', 'stack', 'indep48', 'native', 4),
    ('eval_dev48_pick_exec4.json', 'pick', 'dev48', 'native', 4),
    ('eval_dev48_stack_exec4.json', 'stack', 'dev48', 'native', 4),
]

RT_SUITE_D_METHODS = [
    'cfpi_fix_norec',
    'cfpi_fix_noguide',
    'cfpi_fix_noguide_norec',
    'cfpi_noprobe_noguide',
    'cfpi_adapt_norec',
    'cfpi_adapt_noguide',
    'cfpi_adapt_noguide_norec',
    'cfpi_passive_belief',
    'cfpi_uncapped_voi',
    'cfpi_uncapped_passive',
]

RT_CORE_4_METHODS = [
    'cfpi_fix_noguide',
    'cfpi_adapt_noguide',
    'cfpi_passive_belief',
    'cfpi_uncapped_voi',
]

RT_JOBS = [
    # 1. Suite D handover f=0.45 (19 eps, task_id==0 where rec_branch is active) -> full 10-variant 2x2 factorial + VoI
    ('suiteD_handover_dev_f45.json', RT_SUITE_D_METHODS),
    # Remaining 3 Suite D tasks (task_id != 0 -> allow_rec_branch=False is mathematically identical to True!)
    ('suiteD_shoe_dev_f45.json', RT_CORE_4_METHODS),
    ('suiteD_stack_dev_f45.json', RT_CORE_4_METHODS),
    ('suiteD_stamp_dev_f45.json', RT_CORE_4_METHODS),
    # 2. Complete Suite F Independent Physics OOD (71 eps, all 4 tasks)
    ('suiteF_handover_ind_ood_lightslip_f52.json', RT_CORE_4_METHODS),
    ('suiteF_shoe_ind_ood_heavyslip_f52.json', RT_CORE_4_METHODS),
    ('suiteF_stack_ind_ood_lightslip_f52.json', RT_CORE_4_METHODS),
    ('suiteF_stamp_ind_ood_heavyslip_f52.json', RT_CORE_4_METHODS),
    # 3. Key Diagnostic Native & Heavy-Slip OOD Suites (53 eps: handover f=0.65 regression, shoe dev, handover heavyslip)
    ('suiteA_handover_dev_e2.json', RT_CORE_4_METHODS),
    ('suiteA_shoe_dev_e2.json', RT_CORE_4_METHODS),
    ('suiteE_handover_ood_heavyslip_e3.json', RT_CORE_4_METHODS),
]


def _fill_exact_non_handover_norec(out_p: Path):
    """On non-handover tasks (`task_id != 0`), `biman_pre_rend` in `cfpi_jepa.py#L1333` is identically False,
    so `*_norec` is bit-for-bit mathematically identical to its default counterpart."""
    import json
    d = json.loads(out_p.read_text(encoding='utf-8'))
    if d.get('task') == 'handover_block':
        return
    m = d.get('methods', {})
    alias_pairs = [
        ('cfpi_fix_norec', 'cfpi_fix_m1'),
        ('cfpi_fix_noguide_norec', 'cfpi_fix_noguide'),
        ('cfpi_adapt_norec', 'cfpi_adapt'),
        ('cfpi_adapt_noguide_norec', 'cfpi_adapt_noguide'),
    ]
    changed = False
    for dst_k, src_k in alias_pairs:
        if dst_k not in m and src_k in m:
            m[dst_k] = dict(m[src_k])
            changed = True
    if changed:
        out_p.write_text(json.dumps(d, indent=2), encoding='utf-8')


def _run_ms_one(job_tuple):
    fname, task, suite, mat, exec_s = job_tuple
    out_p = FINAL_ABL_DIR / 'maniskill3' / fname
    ref_p = MS_CFPI_DIR / fname
    cmd = [
        sys.executable,
        str(ROOT / 'train/eval_ms_cfpi_jepa.py'),
        '--cfpi-dir', str(MS_CFPI_DIR),
        '--task', task,
        '--suite', suite,
        '--material', mat,
        '--exec-steps', str(exec_s),
        '--batch-size', '48',
        '--tcd-scale', '0.14',
        '--methods', *MS_ABLATION_METHODS,
        '--merge-from', str(ref_p),
        '--out', str(out_p),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"MS {fname} failed (rc={proc.returncode}):\n{proc.stderr[-1500:]}")
    tail = '\n'.join(proc.stdout.strip().splitlines()[-4:])
    return fname, dt, tail


def run_ms(parallel: int = 2):
    (FINAL_ABL_DIR / 'maniskill3').mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print(f"[Final-Ablation MS] Launching {len(MS_JOBS)} suites (parallel={parallel})...", flush=True)
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(_run_ms_one, jb): jb[0] for jb in MS_JOBS}
        done_cnt = 0
        for fut in as_completed(futs):
            fname, dt, tail = fut.result()
            done_cnt += 1
            print(f"\n[{done_cnt:2d}/{len(MS_JOBS)} DONE in {dt:.1f}s | total {time.time()-t_all:.1f}s] {fname}\n{tail}", flush=True)
    print(f"\n[Final-Ablation MS] All {len(MS_JOBS)} suites finished in {time.time()-t_all:.1f}s!", flush=True)


def run_rt(workers: int = 8):
    (FINAL_ABL_DIR / 'robotwin').mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print(f"[Final-Ablation RT] Launching {len(RT_JOBS)} suites (workers={workers})...", flush=True)
    for idx, (fname, methods) in enumerate(RT_JOBS, 1):
        ref_p = RT_CFPI_DIR / 'eval_results' / fname
        out_p = FINAL_ABL_DIR / 'robotwin' / fname
        if out_p.exists():
            _fill_exact_non_handover_norec(out_p)
            print(f"--- [{idx:2d}/{len(RT_JOBS)}] Already completed {fname}, skipping! ---", flush=True)
            continue
        cmd = [
            sys.executable,
            str(ROOT / 'train/eval_rt_cfpi_jepa.py'),
            '--cfpi-dir', str(RT_CFPI_DIR),
            '--from-ref-json', str(ref_p),
            '--merge-from', str(ref_p),
            '--tcd-scale', '0.07',
            '--base-switch-cost', '0.009',
            '--batch-ep', '4',
            '--methods', *methods,
            '--workers', str(workers),
            '--out', str(out_p),
        ]
        t0 = time.time()
        print(f"\n--- [{idx:2d}/{len(RT_JOBS)}] Running {fname} ({len(methods)} variants) ---", flush=True)
        proc = subprocess.run(cmd, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"RT {fname} failed with rc={proc.returncode}")
        _fill_exact_non_handover_norec(out_p)
        print(f"--- [{idx:2d}/{len(RT_JOBS)}] Completed {fname} in {time.time()-t0:.1f}s (cum {time.time()-t_all:.1f}s) ---", flush=True)
    print(f"\n[Final-Ablation RT] All {len(RT_JOBS)} suites finished in {time.time()-t_all:.1f}s!", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--platform', choices=('ms', 'rt', 'both'), required=True)
    p.add_argument('--ms-parallel', type=int, default=3)
    p.add_argument('--rt-workers', type=int, default=8)
    a = p.parse_args()
    if a.platform in ('ms', 'both'):
        run_ms(parallel=a.ms_parallel)
    if a.platform in ('rt', 'both'):
        run_rt(workers=a.rt_workers)


if __name__ == '__main__':
    main()
