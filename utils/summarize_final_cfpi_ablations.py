"""Final Mechanism-Verification Statistical Aggregator & Publication Figure Generator (`fig25`).

Aggregates isolated zero-retraining ablation JSONs from:
  - `logs/results/ablation/maniskill3/*.json` (14 suites, 2,016 eps/method)
  - `logs/results/ablation/robotwin/*.json` (12 suites, 223 eps/method)
and offline physical identification diagnostics (`fit_ms_cfpi_branches.pt` N=960, `fit_rt_cfpi_branches.pt` N=171),
without modifying any historical evaluation JSONs or checkpoints.

Outputs:
  - `logs/results/ablation/final_ablation_stats.json`
  - `logs/results/figures/fig25_cfpi_final_mechanism_decomposition.{png,pdf}`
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
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

from summarize_cfpi_stats import (
    _paired_mcnemar_from_vectors,
    aggregate_ms_group,
    aggregate_rt_group,
)

MS_ORDER = [
    'aux_m1', 'aux_sameres_m1', 'aawr_flow',
    'cfpi_fix_noguide', 'cfpi_fix_m1',
    'cfpi_noprobe_noguide', 'cfpi_noprobe',
    'cfpi_passive_belief',
    'cfpi_probe_mask', 'cfpi_adapt_noguide', 'cfpi_adapt',
    'cfpi_uncapped_voi', 'cfpi_uncapped_passive',
    'cfpi_distill',
    'tcd_fix_m1', 'tcd_adapt', 'tcd_distill', 'cd_jepa_adapt', 'bcp_adapt',
    'ca3c_adapt', 'dynaguide_m1', 'fwm_m1',
]

RT_ORDER = [
    'aux_m1', 'aux_sameres_m1', 'aawr_flow',
    'cfpi_fix_noguide_norec', 'cfpi_fix_noguide', 'cfpi_fix_norec', 'cfpi_fix_m1',
    'cfpi_noprobe_noguide', 'cfpi_noprobe',
    'cfpi_passive_belief',
    'cfpi_probe_mask',
    'cfpi_adapt_noguide_norec', 'cfpi_adapt_noguide', 'cfpi_adapt_norec', 'cfpi_adapt',
    'cfpi_uncapped_voi', 'cfpi_uncapped_passive',
    'cfpi_distill',
    'tcd_ci_adapt', 'tcd_ci_distill', 'bcp_adapt', 'ca3c_adapt', 'dynaguide_m1', 'fwm_m1',
]

OFFLINE_PHYS_MAE = {
    'ms_all_960': {
        'n': 960,
        'prior_mae_logm': 0.2616, 'passive_nom_mae_logm': 0.1218, 'active_prb_mae_logm': 0.1173,
        'prior_mae_mu': 0.3227, 'passive_nom_mae_mu': 0.1221, 'active_prb_mae_mu': 0.1151,
    },
    'ms_anomalous_ood_608': {
        'n': 608,
        'prior_mae_logm': 0.4131, 'passive_nom_mae_logm': 0.1394, 'active_prb_mae_logm': 0.1341,
        'prior_mae_mu': 0.4226, 'passive_nom_mae_mu': 0.1330, 'active_prb_mae_mu': 0.1241,
    },
    'rt_all_171': {
        'n': 171,
        'prior_mae_logm': 0.3313, 'passive_nom_mae_logm': 0.0719, 'active_prb_mae_logm': 0.0673,
        'prior_mae_mu': 0.3554, 'passive_nom_mae_mu': 0.0855, 'active_prb_mae_mu': 0.0845,
    },
    'rt_anomalous_ood_120': {
        'n': 120,
        'prior_mae_logm': 0.4722, 'passive_nom_mae_logm': 0.0772, 'active_prb_mae_logm': 0.0717,
        'prior_mae_mu': 0.4427, 'passive_nom_mae_mu': 0.0898, 'active_prb_mae_mu': 0.0893,
    },
}


def _extra_ms_diagnostics(files: list, methods: list) -> dict:
    diag = {}
    for m in methods:
        dv, bel, n_tot = 0.0, 0.0, 0
        for d in files:
            for c_v in d['conditions'].values():
                if m in c_v['methods']:
                    md = c_v['methods'][m]
                    ns = int(c_v['n'])
                    dv += float(md.get('avg_dv_norm', 0.0)) * ns
                    bel += float(md.get('avg_bel_norm', 0.0)) * ns
                    n_tot += ns
        if n_tot > 0:
            diag[m] = {'avg_dv_norm': round(dv / n_tot, 4), 'avg_bel_norm': round(bel / n_tot, 4)}
    return diag


def _extra_rt_diagnostics(suites: list, methods: list) -> dict:
    diag = {}
    for m in methods:
        rec, bel, n_tot = 0.0, 0.0, 0
        for s in suites:
            if m in s['methods']:
                md = s['methods'][m]
                ns = len(md['end_by_source'])
                rec += float(md.get('avg_rec_frac', 0.0)) * ns
                bel += float(md.get('avg_bel_norm', 0.0)) * ns
                n_tot += ns
        if n_tot > 0:
            diag[m] = {'avg_rec_frac': round(rec / n_tot, 4), 'avg_bel_norm': round(bel / n_tot, 4)}
    return diag


def plot_fig25(summary: dict, fig_dir: Path):
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
        'font.size': 8.4,
        'axes.titlesize': 9.6,
        'axes.titleweight': 'bold',
        'axes.labelsize': 8.6,
        'xtick.labelsize': 7.8,
        'ytick.labelsize': 8.0,
        'legend.fontsize': 7.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.8,
        'axes.grid': True,
        'grid.alpha': 0.22,
        'grid.linestyle': '--',
        'figure.dpi': 300,
        'savefig.dpi': 300,
    })

    fig = plt.figure(figsize=(14.4, 8.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.26)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # --- Panel (a) Hero: Training-Time CFPI Policy Improvement vs Test-Time JEPA Guidance (ManiSkill3 2,016 Eps) ---
    ms_std = summary['maniskill3']['standard_1440']
    ms_ood = summary['maniskill3']['combined_physood_576']
    ladder_a = [
        ('aux_m1', 'Future-Aux (Base)'),
        ('aux_sameres_m1', 'Aux-SameRes (Naive Data)'),
        ('aawr_flow', 'AAWR-Flow (Priv. RL)'),
        ('cfpi_fix_noguide', 'CFPI-Fix (Train Only, tcd=0)'),
        ('cfpi_fix_m1', 'CFPI-Fix (+Test Guide)'),
        ('cfpi_noprobe_noguide', 'CFPI-NoProbe (Train+k*, tcd=0)'),
        ('cfpi_noprobe', 'CFPI-NoProbe (+Test Guide)'),
        ('cfpi_distill', 'CFPI-Distill (Zero-Grad Mid)'),
    ]
    ladder_a = [(k, lbl) for k, lbl in ladder_a if k in ms_std and k in ms_ood]
    ya = np.arange(len(ladder_a))
    hb = 0.36
    v_std = [ms_std[k]['rate_pct'] for k, _ in ladder_a]
    v_ood = [ms_ood[k]['rate_pct'] for k, _ in ladder_a]

    col_std = ['#cbd5e1' if not k.startswith('cfpi') else ('#93c5fd' if 'noguide' in k else '#fca5a5') for k, _ in ladder_a]
    col_ood = ['#64748b' if not k.startswith('cfpi') else ('#1d4ed8' if 'noguide' in k else '#b91c1c') for k, _ in ladder_a]

    ax_a.barh(ya - hb / 2, v_std, height=hb, color=col_std, edgecolor='#1e293b', linewidth=0.65,
              label='Standard Benchmark (n = 1,440)')
    ax_a.barh(ya + hb / 2, v_ood, height=hb, color=col_ood, edgecolor='#1e293b', linewidth=0.70,
              label='Unseen PhysOOD + Confirm (n = 576)')
    for i, (k, _) in enumerate(ladder_a):
        s1, n1 = ms_std[k]['succ'], ms_std[k]['n']
        s2, n2 = ms_ood[k]['succ'], ms_ood[k]['n']
        fw = 'bold' if 'noguide' in k or k in ('cfpi_noprobe', 'cfpi_distill') else 'normal'
        ax_a.text(v_std[i] + 0.6, ya[i] - hb / 2, f"{v_std[i]:.1f}% ({s1}/{n1})", va='center', fontsize=7.0, color='#334155')
        ax_a.text(v_ood[i] + 0.6, ya[i] + hb / 2, f"{v_ood[i]:.1f}% ({s2}/{n2})", va='center', fontsize=7.1, fontweight=fw)

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([lbl for _, lbl in ladder_a])
    ax_a.set_xlim(0, 106.0)
    ax_a.set_ylim(-0.65, len(ladder_a) + 0.55)
    ax_a.set_xlabel('Closed-Loop End-of-Episode Success Rate (%)')
    ax_a.set_title('(a) Training-Time CFPI vs. Test-Time Guidance (ManiSkill3, 2,016 Eps)', pad=7)
    ax_a.legend(loc='upper left', ncol=2, fontsize=7.2, frameon=True, facecolor='white', framealpha=0.94)

    # --- Panel (b): RoboTwin Suite D Drop-Recovery 2x2 Factorial (`rec_branch` x `tcd_scale`) ---
    rt_d = summary['robotwin']['suite_d_71']
    rt_f45 = summary['robotwin']['handover_f45_19']
    items_b = [
        ('aux_m1', 'Future-Aux\n(Orig)'),
        ('aux_sameres_m1', 'Aux-SameRes\n(Diluted)'),
        ('aawr_flow', 'AAWR-Flow\n(Priv. RL)'),
        ('cfpi_adapt_noguide_norec', 'CFPI (tcd=0)\nNo RecBr.'),
        ('cfpi_adapt_norec', 'CFPI (+Guide)\nNo RecBr.'),
        ('cfpi_adapt_noguide', 'CFPI (tcd=0)\n+ RecBr.'),
        ('cfpi_adapt', 'CFPI-JEPA\n(Full)'),
    ]
    items_b = [(k, lbl) for k, lbl in items_b if k in rt_d and k in rt_f45]
    xb = np.arange(len(items_b))
    wb = 0.36
    vd_all = [rt_d[k]['rate_pct'] for k, _ in items_b]
    vd_f45 = [rt_f45[k]['rate_pct'] for k, _ in items_b]

    ax_b.bar(xb - wb / 2, vd_all, width=wb, color='#3b82f6', edgecolor='#1e293b', linewidth=0.65,
             label='Suite D All Drop-Recovery (n = 71)')
    ax_b.bar(xb + wb / 2, vd_f45, width=wb, color='#dc2626', edgecolor='#1e293b', linewidth=0.65,
             label='Pre-Rendezvous Drop f=0.45 (n = 19)')
    for i, (k, _) in enumerate(items_b):
        s1 = rt_d[k]['succ']
        s2 = rt_f45[k]['succ']
        ax_b.text(xb[i] - wb / 2, vd_all[i] + 0.5, f"{s1}/71", ha='center', va='bottom', fontsize=6.9, fontweight='bold')
        ax_b.text(xb[i] + wb / 2, vd_f45[i] + 0.5, f"{s2}/19", ha='center', va='bottom', fontsize=6.9, color='#991b1b', fontweight='bold')

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in items_b], fontsize=7.2)
    ax_b.set_ylim(0, max(max(vd_all + vd_f45) + 7.5, 29.0))
    ax_b.set_ylabel('Drop-Recovery Success Rate (%)')
    ax_b.set_title('(b) RoboTwin Drop-Recovery Factorial: Adapter vs. RecBranch', pad=7)
    ax_b.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.92)

    # --- Panel (c): Active Probing vs Passive Belief vs Uncapped VoI on Unseen Physics OOD ---
    ms_c48 = summary['maniskill3']['confirm48_288']
    ms_c_stk = summary['maniskill3']['confirm48_stack_144']
    ms_c_pck = summary['maniskill3']['confirm48_pick_144']
    items_c = [
        ('cfpi_noprobe', 'NoProbe\n(Neutral Belief)'),
        ('cfpi_passive_belief', 'Passive-Belief\n(0% Probe)'),
        ('cfpi_probe_mask', 'Probe-Mask\n(Mech. Cost Only)'),
        ('cfpi_adapt', 'CFPI-Adapt\n(Capped VoI)'),
        ('cfpi_uncapped_voi', 'Uncapped-VoI\n(Raw dV_mech)'),
        ('cfpi_uncapped_passive', 'Uncapped-VoI\n+ Passive'),
    ]
    items_c = [(k, lbl) for k, lbl in items_c if k in ms_c48]
    xc = np.arange(len(items_c))
    wc = 0.25
    v_tot = [ms_c48[k]['rate_pct'] for k, _ in items_c]
    v_stk = [ms_c_stk[k]['rate_pct'] for k, _ in items_c]
    v_pck = [ms_c_pck[k]['rate_pct'] for k, _ in items_c]
    prb_c = [100.0 * ms_c48[k]['avg_probe_frac'] for k, _ in items_c]

    ax_c.bar(xc - wc, v_tot, width=wc, color='#0f766e', edgecolor='#1e293b', linewidth=0.65, label='Confirm48 Total (n = 288)')
    ax_c.bar(xc, v_stk, width=wc, color='#f59e0b', edgecolor='#1e293b', linewidth=0.65, label='Stack 2.25x Slip (n = 144)')
    ax_c.bar(xc + wc, v_pck, width=wc, color='#93c5fd', edgecolor='#1e293b', linewidth=0.65, label='Pick 0.45x Slip (n = 144)')
    for i, (k, _) in enumerate(items_c):
        ax_c.text(xc[i] - wc, v_tot[i] + 1.0, f"{ms_c48[k]['succ']}\n(p={prb_c[i]:.1f}%)",
                  ha='center', va='bottom', fontsize=6.4, fontweight='bold', color='#115e59')
        ax_c.text(xc[i], v_stk[i] + 1.0, f"{ms_c_stk[k]['succ']}", ha='center', va='bottom', fontsize=6.7, color='#92400e')
        ax_c.text(xc[i] + wc, v_pck[i] + 1.0, f"{ms_c_pck[k]['succ']}", ha='center', va='bottom', fontsize=6.7, color='#1e3a8a')

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in items_c], fontsize=7.3)
    ax_c.set_ylim(0, 96.0)
    ax_c.set_ylabel('Confirm48 Unseen OOD Success (%)')
    ax_c.set_title('(c) Active vs. Passive Information & Uncapped VoI (Confirm48, mu=0.15)', pad=7)
    ax_c.legend(loc='upper right', ncol=3, fontsize=6.9, frameon=True, facecolor='white', framealpha=0.92)

    # --- Panel (d): Passive Nominal Interaction vs Active Probe Physics Identification MAE ---
    cats = [
        'MS OOD\nlog(mass)\n(n=608)',
        'MS OOD\nfriction mu\n(n=608)',
        'RT OOD\nlog(mass)\n(n=120)',
        'RT OOD\nfriction mu\n(n=120)',
    ]
    ms_o = OFFLINE_PHYS_MAE['ms_anomalous_ood_608']
    rt_o = OFFLINE_PHYS_MAE['rt_anomalous_ood_120']
    v_pri = [ms_o['prior_mae_logm'], ms_o['prior_mae_mu'], rt_o['prior_mae_logm'], rt_o['prior_mae_mu']]
    v_pas = [ms_o['passive_nom_mae_logm'], ms_o['passive_nom_mae_mu'], rt_o['passive_nom_mae_logm'], rt_o['passive_nom_mae_mu']]
    v_act = [ms_o['active_prb_mae_logm'], ms_o['active_prb_mae_mu'], rt_o['active_prb_mae_logm'], rt_o['active_prb_mae_mu']]

    xd = np.arange(len(cats))
    wd = 0.25
    ax_d.bar(xd - wd, v_pri, width=wd, color='#cbd5e1', edgecolor='#334155', linewidth=0.65, label='Neutral Prior (Pre-Contact)')
    ax_d.bar(xd, v_pas, width=wd, color='#38bdf8', edgecolor='#0369a1', linewidth=0.70, label='Passive Natural Contact (a_nom)')
    ax_d.bar(xd + wd, v_act, width=wd, color='#e11d48', edgecolor='#881337', linewidth=0.70, label='Active Micro-Probe (a_probe)')
    for i in range(len(cats)):
        ax_d.text(xd[i] - wd, v_pri[i] + 0.008, f"{v_pri[i]:.3f}", ha='center', va='bottom', fontsize=6.8, color='#475569')
        ax_d.text(xd[i], v_pas[i] + 0.008, f"{v_pas[i]:.3f}", ha='center', va='bottom', fontsize=6.9, fontweight='bold', color='#0369a1')
        ax_d.text(xd[i] + wd, v_act[i] + 0.008, f"{v_act[i]:.3f}", ha='center', va='bottom', fontsize=6.9, fontweight='bold', color='#9f1239')

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cats, fontsize=7.6)
    ax_d.set_ylim(0, 0.64)
    ax_d.set_ylabel('Physical Parameter Estimation MAE (lower is better)')
    ax_d.set_title('(d) Passive Interaction Already Captures 93%-98% of Physics ID Gain', pad=7)
    ax_d.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.94)

    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(fig_dir / f'fig25_cfpi_final_mechanism_decomposition.{ext}', bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--abl-dir', type=Path,
                   default=_pkg_cfg.ABLATION_RESULTS_DIR)
    p.add_argument('--fig-dir', type=Path,
                   default=None)
    a = p.parse_args()

    ms_dir = a.abl_dir / 'maniskill3'
    rt_dir = a.abl_dir / 'robotwin'
    ms_named = [(fp.name, json.loads(fp.read_text(encoding='utf-8'))) for fp in sorted(ms_dir.glob('eval_*.json'))]
    ms_files = [d for _, d in ms_named]
    rt_files = [(fp.name, json.loads(fp.read_text(encoding='utf-8'))) for fp in sorted(rt_dir.glob('*.json'))]

    ms_std_f = [d for nm, d in ms_named if any(x in nm for x in ('dev48_', 'indep48_', 'res48_'))]
    ms_dev_e2_f = [d for nm, d in ms_named if 'dev48_' in nm and 'exec2' in nm]
    ms_held_e2_f = [d for nm, d in ms_named if any(x in nm for x in ('indep48_', 'res48_')) and 'exec2' in nm]
    ms_held_864_f = [d for nm, d in ms_named if any(x in nm for x in ('indep48_', 'res48_'))]
    ms_p48_f = [d for nm, d in ms_named if 'physood48_' in nm]
    ms_c48_f = [d for nm, d in ms_named if 'confirm48_' in nm]
    ms_c48_stk = [d for nm, d in ms_named if 'confirm48_stack' in nm]
    ms_c48_pck = [d for nm, d in ms_named if 'confirm48_pick' in nm]
    ms_comb_ood = ms_p48_f + ms_c48_f

    ms_std, v_ms_std = aggregate_ms_group(ms_std_f, MS_ORDER)
    ms_dev_e2, v_ms_dev2 = aggregate_ms_group(ms_dev_e2_f, MS_ORDER)
    ms_held_e2, v_ms_he2 = aggregate_ms_group(ms_held_e2_f, MS_ORDER)
    ms_held_864, v_ms_h864 = aggregate_ms_group(ms_held_864_f, MS_ORDER)
    ms_p48, v_ms_p48 = aggregate_ms_group(ms_p48_f, MS_ORDER)
    ms_c48, v_ms_c48 = aggregate_ms_group(ms_c48_f, MS_ORDER)
    ms_c_stk, v_ms_cstk = aggregate_ms_group(ms_c48_stk, MS_ORDER)
    ms_c_pck, v_ms_cpck = aggregate_ms_group(ms_c48_pck, MS_ORDER)
    ms_ood576, v_ms_ood = aggregate_ms_group(ms_comb_ood, MS_ORDER)
    ms_all2016, v_ms_all = aggregate_ms_group(ms_files, MS_ORDER)

    ms_refs = [
        'aux_m1', 'aux_sameres_m1', 'aawr_flow', 'cfpi_fix_noguide', 'cfpi_fix_m1',
        'cfpi_noprobe_noguide', 'cfpi_noprobe', 'cfpi_passive_belief', 'cfpi_probe_mask',
        'cfpi_adapt_noguide', 'cfpi_adapt', 'cfpi_uncapped_voi', 'cfpi_uncapped_passive', 'cfpi_distill',
    ]

    rt_d_s = [d for nm, d in rt_files if nm.startswith('suiteD_')]
    rt_f45_s = [d for nm, d in rt_files if nm == 'suiteD_handover_dev_f45.json']
    rt_f_s = [d for nm, d in rt_files if nm.startswith('suiteF_')]
    rt_ae_s = [d for nm, d in rt_files if nm.startswith(('suiteA_', 'suiteE_'))]
    rt_all_s = [d for _, d in rt_files]

    rt_d, v_rt_d = aggregate_rt_group(rt_d_s, RT_ORDER)
    rt_f45, v_rt_f45 = aggregate_rt_group(rt_f45_s, RT_ORDER)
    rt_f, v_rt_f = aggregate_rt_group(rt_f_s, RT_ORDER)
    rt_ae, v_rt_ae = aggregate_rt_group(rt_ae_s, RT_ORDER)
    rt_all, v_rt_all = aggregate_rt_group(rt_all_s, RT_ORDER)

    rt_refs = [
        'aux_m1', 'aux_sameres_m1', 'aawr_flow',
        'cfpi_fix_noguide_norec', 'cfpi_fix_noguide', 'cfpi_fix_norec', 'cfpi_fix_m1',
        'cfpi_noprobe_noguide', 'cfpi_noprobe', 'cfpi_passive_belief', 'cfpi_probe_mask',
        'cfpi_adapt_noguide_norec', 'cfpi_adapt_noguide', 'cfpi_adapt_norec', 'cfpi_adapt',
        'cfpi_uncapped_voi', 'cfpi_uncapped_passive', 'cfpi_distill', 'tcd_ci_adapt',
    ]

    summary = {
        'offline_phys_mae': OFFLINE_PHYS_MAE,
        'maniskill3': {
            'all_2016': ms_all2016,
            'standard_1440': ms_std,
            'heldout_864': ms_held_864,
            'heldout_e2_576': ms_held_e2,
            'dev48_e2_288': ms_dev_e2,
            'physood48_288': ms_p48,
            'confirm48_288': ms_c48,
            'confirm48_stack_144': ms_c_stk,
            'confirm48_pick_144': ms_c_pck,
            'combined_physood_576': ms_ood576,
            'diagnostics_confirm48': _extra_ms_diagnostics(ms_c48_f, ms_refs),
            'diagnostics_all2016': _extra_ms_diagnostics(ms_files, ms_refs),
            'paired_mcnemar': {
                'standard_1440': {k: _paired_mcnemar_from_vectors(v_ms_std, k, ms_refs) for k in ms_refs if k in v_ms_std},
                'combined_physood_576': {k: _paired_mcnemar_from_vectors(v_ms_ood, k, ms_refs) for k in ms_refs if k in v_ms_ood},
                'confirm48_288': {k: _paired_mcnemar_from_vectors(v_ms_c48, k, ms_refs) for k in ms_refs if k in v_ms_c48},
                'all_2016': {k: _paired_mcnemar_from_vectors(v_ms_all, k, ms_refs) for k in ms_refs if k in v_ms_all},
            },
        },
        'robotwin': {
            'suite_d_71': rt_d,
            'handover_f45_19': rt_f45,
            'suite_f_ind_ood_71': rt_f,
            'key_suite_ae_53': rt_ae,
            'rep_all_195': rt_all,
            'per_suite': {
                nm: {
                    m: {
                        'succ': d['methods'][m]['success_at_end'],
                        'n': len(d['methods'][m]['end_by_source']),
                        'avg_k': d['methods'][m].get('avg_exec_wp', d['exec_wp']),
                        'avg_probe_frac': d['methods'][m].get('avg_probe_frac', 0.0),
                        'avg_rec_frac': d['methods'][m].get('avg_rec_frac', 0.0),
                        'avg_bel_norm': d['methods'][m].get('avg_bel_norm', 0.0),
                    }
                    for m in RT_ORDER if m in d['methods']
                }
                for nm, d in rt_files
            },
            'diagnostics_suite_d': _extra_rt_diagnostics(rt_d_s, rt_refs),
            'diagnostics_rep_195': _extra_rt_diagnostics(rt_all_s, rt_refs),
            'paired_mcnemar': {
                'suite_d_71': {k: _paired_mcnemar_from_vectors(v_rt_d, k, rt_refs) for k in rt_refs if k in v_rt_d},
                'suite_f_ind_ood_71': {k: _paired_mcnemar_from_vectors(v_rt_f, k, rt_refs) for k in rt_refs if k in v_rt_f},
                'rep_all_195': {k: _paired_mcnemar_from_vectors(v_rt_all, k, rt_refs) for k in rt_refs if k in v_rt_all},
            },
        },
    }

    out_json = a.abl_dir / 'final_ablation_stats.json'
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f"[Final-Ablation-Stats] Wrote -> {out_json}", flush=True)

    if a.fig_dir is not None:
        plot_fig25(summary, a.fig_dir)


if __name__ == '__main__':
    main()
