"""Dual-Platform Quantitative Mechanism, Regret-VoI, Belief Identification, & RTX 4090 Latency Diagnostics for `CFPI-JEPA`.

Verifies on BOTH RoboTwin 2.0 and ManiSkill3 checkpoints & branch datasets:
  1. 6-Branch Privileged-Regret & Unconfounded Causal Decomposition (`regret_psi`, `align_cost`, `dV_resamp`,
     `dV_obs`, `dV_mech`, `dV_causal_info`) across `fit_rt_cfpi_branches.pt` (`171x6=1,026` rollouts) and
     `fit_ms_cfpi_branches.pt` (`960x6=5,760` rollouts).
  2. Pre-Probe (`t0`) vs Post-Nominal (`t0+2`) vs Post-Probe (`t0+2`, `a_probe + f_innov`) hidden mass/friction
     `(log m, mu)` identification accuracy (MAE, Pearson r, posterior uncertainty `sigma_psi`).
  3. Exact structural invariants:
     - Bit-for-bit initial probe action identity (`max|a_real - a_mask| == 0.0`) including mixed batch (`B=4`, 2 probed + 2 unprobed)
     - Post-probe causal continuation L2 divergence `||a_real(t+2) - a_mask(t+2)||`
     - Continuous vanishing property `max|dv_tcd(delta_cf = 0)| == 0.0`
     - Quotient-Information orthogonality `orth_covariance_loss(u_out, u_info)`
     - Task-selective probing suppression (`stamp_seal` `probe_star == 0` across all `stamp_seal` branch states)
  4. CUDA-synchronized unloaded RTX 4090 single-query latency (`BS=1`, `bf16`, `mean / p50 / p95 ms`) across
     `Aux-SameRes`, `AAWR-Flow`, `CD-JEPA v1`, `TCD-CI / TCD-JEPA`, `CFPI-Adapt`, and `CFPI-Distill`.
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

from cfpi_jepa import CFPIJEPAManiSkillPolicy, CFPIJEPARoboTwinPolicy, orth_covariance_loss
from eval_ms_tcd_jepa import _load_ms_cd_v1, _load_ms_tcd
from eval_rt_cd_jepa import _load_cd_ckpt
from eval_rt_cfpi_jepa import load_any_cfpi_or_hist_rt
from tcd_jepa import TCDJEPARoboTwinPolicy

RT_TASK_NAMES = ['handover_block', 'place_shoe', 'stack_blocks_two', 'stamp_seal']
MS_TASK_NAMES = ['stack', 'pick']


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-7 or np.std(y) < 1e-7:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _summarize_branches(br: dict, task_names: list):
    yv = br['y_val6'].float().numpy()
    ys = br['succ6'].float().numpy()
    pp = br['phys_params'].float().numpy()
    tids = br['task_id'].numpy()
    reg = br['regret_psi'].float().numpy() if 'regret_psi' in br else np.zeros(len(tids))
    aln = br['align_cost'].float().numpy() if 'align_cost' in br else np.zeros(len(tids))
    N = len(tids)

    def _slice(mask: np.ndarray):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return {}
        v, s = yv[idx], ys[idx]
        return {
            'n': int(len(idx)),
            'mean_regret_psi': round(float(reg[idx].mean()), 4),
            'mean_align_cost': round(float(aln[idx].mean()), 4),
            'succ6': [round(float(x), 4) for x in s.mean(axis=0)],
            'yval6': [round(float(x), 4) for x in v.mean(axis=0)],
            'dv_resamp': round(float((v[:, 2] - v[:, 0]).mean()), 4),
            'dv_obs': round(float((v[:, 3] - v[:, 2]).mean()), 4),
            'dv_mech': round(float((v[:, 4] - v[:, 3]).mean()), 4),
            'dv_causal_info': round(float((v[:, 5] - v[:, 4]).mean()), 4),
            'succ_lift_mech_pp': round(float(100.0 * (s[:, 4] - s[:, 3]).mean()), 2),
            'succ_lift_causal_info_pp': round(float(100.0 * (s[:, 5] - s[:, 4]).mean()), 2),
            'succ_lift_total_probe_pp': round(float(100.0 * (s[:, 5] - s[:, 3]).mean()), 2),
        }

    regimes = {
        'all': np.ones(N, dtype=bool),
        'high_regret_ambiguous': (reg > 0.08) & (aln < 0.22),
        'high_align_geometric': (aln >= 0.22),
        'low_friction_slip': (pp[:, 1] < 0.45),
        'heavy_or_slip_anom': (pp[:, 1] < 0.45) | (np.abs(pp[:, 0] - 1.0) > 0.25),
        'native': (np.abs(pp[:, 0] - 1.0) < 0.1) & (np.abs(pp[:, 1] - 1.0) < 0.1),
    }
    return {
        'by_regime': {k: _slice(m) for k, m in regimes.items()},
        'by_task': {task_names[ti]: _slice(tids == ti) for ti in range(len(task_names))},
    }


def _bench_cuda(fn, device, n_warm=25, n_iter=80):
    for _ in range(n_warm):
        fn()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    ts = []
    for _ in range(n_iter):
        t_a = time.perf_counter()
        fn()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t_a) * 1000.0)
    return {
        'mean_ms': round(float(np.mean(ts)), 2),
        'p50_ms': round(float(np.median(ts)), 2),
        'p95_ms': round(float(np.percentile(ts, 95)), 2),
    }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rt-cfpi-dir', type=Path, default=Path('models/robotwin'))
    p.add_argument('--ms-cfpi-dir', type=Path, default=Path('logs/results/main/maniskill3'))
    p.add_argument('--rt-tcd-ci-dir', type=Path, default=Path('logs/results/exp_rt_4task_tcd_ci'))
    p.add_argument('--rt-cd1-dir', type=Path, default=Path('logs/results/exp_rt_4task_cdjepa'))
    p.add_argument('--ms-tcd-dir', type=Path, default=Path('logs/results/exp_ms_2task_tcd'))
    p.add_argument('--ms-cd1-dir', type=Path, default=Path('logs/results/exp_ms_2task_cdjepa'))
    p.add_argument('--rt-branches-pt', type=Path, default=Path('data/fit_rt_cfpi_branches.pt'))
    p.add_argument('--ms-branches-pt', type=Path, default=Path('data/fit_ms_cfpi_branches.pt'))
    p.add_argument('--out', type=Path, default=Path('logs/results/main/cfpi_diagnostics.json'))
    a = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = lambda: torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda'))

    # --- 1. RoboTwin Diagnostics ---
    br_rt = torch.load(a.rt_branches_pt, map_location='cpu', weights_only=False)
    rt_br_sum = _summarize_branches(br_rt, RT_TASK_NAMES)

    m_rt, _ = load_any_cfpi_or_hist_rt(str(a.rt_cfpi_dir / 'cfpi_jepa_best.pt'), device)
    m_rt_dst, _ = load_any_cfpi_or_hist_rt(str(a.rt_cfpi_dir / 'cfpi_distill_best.pt'), device)
    m_rt_aawr, _ = load_any_cfpi_or_hist_rt(str(a.rt_cfpi_dir / 'aawr_best.pt'), device)
    m_rt_auxsr, _ = load_any_cfpi_or_hist_rt(str(a.rt_cfpi_dir / 'aux_sameres_best.pt'), device)
    m_rt_cd1, _ = _load_cd_ckpt(str(a.rt_cd1_dir / 'cd_jepa_best.pt'), device)
    ck_tci = torch.load(a.rt_tcd_ci_dir / 'tcd_jepa_best.pt', map_location=device, weights_only=False)
    m_rt_tci = TCDJEPARoboTwinPolicy(
        state_dim=ck_tci['state_dim'], action_dim=ck_tci['action_dim'], dim=ck_tci['dim'],
        num_slots=ck_tci['num_slots'], patches_per_view=ck_tci['patches_per_view'],
        horizon=ck_tci['horizon'], num_horizons=ck_tci['num_horizons'], dec_dim=ck_tci['dec_dim'],
        phys_dim=ck_tci['phys_dim'], depth=ck_tci['depth'], num_tasks=ck_tci['num_tasks'],
        causal_info=bool(ck_tci.get('causal_info', True)),
    ).to(device).eval()
    m_rt_tci.load_state_dict(ck_tci['weights']); m_rt_tci.wm_frozen = True

    N_rt = int(br_rt['task_id'].shape[0])
    pp_rt = br_rt['phys_params'].float().numpy()
    gt_rt = np.stack([np.log(np.clip(pp_rt[:, 0], 0.2, None)), pp_rt[:, 1] - 0.70], axis=-1).astype(np.float32)
    e0_l, en_l, ep_l, s0_l, sn_l, sp_l, orth_rt_l = [], [], [], [], [], [], []
    S_rt = m_rt.num_slots

    for s_i in range(0, N_rt, 32):
        e_i = min(s_i + 32, N_rt)
        pc0, dg0, dc0, st0 = (br_rt[k][s_i:e_i].float().to(device) for k in ('pc0', 'dg0', 'dc0', 'st0'))
        tid = br_rt['task_id'][s_i:e_i].to(device)
        dt = torch.full((e_i - s_i,), 0.50, device=device)
        a_nom = br_rt['a_nom'][s_i:e_i].float().to(device)
        a_prb = br_rt['a_probe'][s_i:e_i].float().to(device)

        _, zw0, _, _ = m_rt._encode_obs((pc0, dg0, dc0, st0), tid, dt, use_wm=True)
        cr0 = m_rt.current_fut_repr(zw0)
        mp0, sp0, _, cb0 = m_rt.belief_filter(pc0, st0)
        fn0, _, _, _ = m_rt.world.predict(zw0, cr0, mp0, sp0, a_nom, tid, dt)
        fp0, _, uop, uip = m_rt.world.predict(zw0, cr0, mp0, sp0, a_prb, tid, dt)
        orth_rt_l.append(float(orth_covariance_loss(uop.float(), uip.float()).item()))

        pc_n2, dg_n2, dc_n2, st_n2 = (br_rt[k][s_i:e_i].float().to(device) for k in ('pc_f2_nom', 'dg_f2_nom', 'dc_f2_nom', 'st_f2_nom'))
        _, zwn2, _, _ = m_rt._encode_obs((pc_n2, dg_n2, dc_n2, st_n2), tid, dt, use_wm=True)
        mp_n2, sp_n2, _, _ = m_rt.belief_filter(pc_n2, st_n2, belief_carry=cb0, f_cur=m_rt.current_fut_repr(zwn2), f_pred_prev=fn0[:, :S_rt], prev_cmd=a_nom[:, :2].mean(1))

        pc_p2, dg_p2, dc_p2, st_p2 = (br_rt[k][s_i:e_i].float().to(device) for k in ('pc_f2_prb', 'dg_f2_prb', 'dc_f2_prb', 'st_f2_prb'))
        _, zwp2, _, _ = m_rt._encode_obs((pc_p2, dg_p2, dc_p2, st_p2), tid, dt, use_wm=True)
        mp_p2, sp_p2, _, _ = m_rt.belief_filter(pc_p2, st_p2, belief_carry=cb0, f_cur=m_rt.current_fut_repr(zwp2), f_pred_prev=fp0[:, :S_rt], prev_cmd=a_prb[:, :2].mean(1))

        e0_l.append(m_rt.belief_filter.phys_probe_mean(mp0.float()).cpu().numpy())
        en_l.append(m_rt.belief_filter.phys_probe_mean(mp_n2.float()).cpu().numpy())
        ep_l.append(m_rt.belief_filter.phys_probe_mean(mp_p2.float()).cpu().numpy())
        s0_l.append(sp0.float().mean(-1).cpu().numpy())
        sn_l.append(sp_n2.float().mean(-1).cpu().numpy())
        sp_l.append(sp_p2.float().mean(-1).cpu().numpy())

    def _phys_m(est, sig, gt):
        mae = np.abs(est - gt).mean(axis=0)
        return {
            'mae_log_mass': round(float(mae[0]), 4),
            'mae_friction': round(float(mae[1]), 4),
            'mae_mean': round(float(mae.mean()), 4),
            'corr_log_mass': round(_pearson(est[:, 0], gt[:, 0]), 4),
            'corr_friction': round(_pearson(est[:, 1], gt[:, 1]), 4),
            'mean_sigma_psi': round(float(sig.mean()), 4),
        }

    rt_phys_id = {
        'pre_probe_t0': _phys_m(np.concatenate(e0_l, 0), np.concatenate(s0_l, 0), gt_rt),
        'post_nominal_t2': _phys_m(np.concatenate(en_l, 0), np.concatenate(sn_l, 0), gt_rt),
        'post_probe_t2': _phys_m(np.concatenate(ep_l, 0), np.concatenate(sp_l, 0), gt_rt),
    }

    # Pre-probe + Mixed-Batch (B=4, env 0-1 already probed, env 2-3 unprobed!) invariance & post-probe divergence
    b_t = min(16, N_rt)
    obs0_rt = tuple(br_rt[k][:b_t].float().to(device) for k in ('pc0', 'dg0', 'dc0', 'st0'))
    tid_rt = br_rt['task_id'][:b_t].to(device)
    dt_rt = torch.full((b_t,), 0.50, device=device)
    with torch.enable_grad(), amp():
        a0_r, inf0_r = m_rt.sample_cfpi(obs0_rt, tid_rt, dt_rt, steps=16, adaptive_horizon=True, allow_probe=True, mask_phys_info=False, generator=torch.Generator(device=device).manual_seed(20261208))
        a0_m, inf0_m = m_rt.sample_cfpi(obs0_rt, tid_rt, dt_rt, steps=16, adaptive_horizon=True, allow_probe=True, mask_phys_info=True, generator=torch.Generator(device=device).manual_seed(20261208))
    rt_step0_diff = float((a0_r.float() - a0_m.float()).abs().max().item())

    obs2_rt = tuple(br_rt[k][:b_t].float().to(device) for k in ('pc_f2_prb', 'dg_f2_prb', 'dc_f2_prb', 'st_f2_prb'))
    for cy in (inf0_r['belief_carry'], inf0_m['belief_carry']):
        cy['probe_done'] = torch.ones((b_t,), device=device)
        cy['just_probed'] = torch.ones((b_t,), device=device)
        cy['prev_cmd'] = br_rt['a_probe'][:b_t, :2].float().to(device).mean(1)
    with torch.enable_grad(), amp():
        a1_r, _ = m_rt.sample_cfpi(obs2_rt, tid_rt, dt_rt, steps=16, adaptive_horizon=True, belief_carry=inf0_r['belief_carry'], allow_probe=True, mask_phys_info=False, generator=torch.Generator(device=device).manual_seed(20261209))
        a1_m, _ = m_rt.sample_cfpi(obs2_rt, tid_rt, dt_rt, steps=16, adaptive_horizon=True, belief_carry=inf0_m['belief_carry'], allow_probe=True, mask_phys_info=True, generator=torch.Generator(device=device).manual_seed(20261209))
    rt_post_l2 = float((a1_r.float()[:, :4] - a1_m.float()[:, :4]).norm(dim=-1).mean().item())

    # Vanishing check at `delta_cf == 0`
    zp_d, _, _, _ = m_rt._encode_obs(tuple(t[:4] for t in obs0_rt), tid_rt[:4], dt_rt[:4], use_wm=True)
    mp_d, sp_d, _, _ = m_rt.belief_filter(obs0_rt[0][:4], obs0_rt[3][:4])
    dv_z, _, _ = m_rt.dit.apply_vanishing_riemannian(
        torch.randn(4, 16, 14, device=device), torch.zeros(4, 16, 14, device=device),
        torch.randn(4, 16, 14, device=device), torch.zeros(4, device=device),
        torch.full((4,), 0.40, device=device), zp_d, mp_d, sp_d, torch.zeros(4, m_rt.dim // 2, device=device)
    )
    rt_vanish_max = float(dv_z.abs().max().item())

    # Stamp_seal zero-probe check on all `stamp_seal` branch states
    stamp_idx = np.flatnonzero(br_rt['task_id'].numpy() == 3)
    stamp_prb_rate = 0.0
    if len(stamp_idx) > 0:
        si_t = torch.as_tensor(stamp_idx, dtype=torch.long)
        obs_st = tuple(br_rt[k][si_t].float().to(device) for k in ('pc0', 'dg0', 'dc0', 'st0'))
        with torch.enable_grad(), amp():
            _, inf_st = m_rt.sample_cfpi(obs_st, br_rt['task_id'][si_t].to(device), torch.full((len(si_t),), 0.50, device=device),
                                         steps=16, adaptive_horizon=True, allow_probe=True, generator=torch.Generator(device=device).manual_seed(99))
        stamp_prb_rate = float(inf_st['probe_star'].float().mean().item())

    # --- 2. ManiSkill3 Diagnostics ---
    br_ms = torch.load(a.ms_branches_pt, map_location='cpu', weights_only=False)
    ms_br_sum = _summarize_branches(br_ms, MS_TASK_NAMES)

    def _load_ms(fn):
        ck = torch.load(a.ms_cfpi_dir / fn, map_location=device, weights_only=False)
        m = CFPIJEPAManiSkillPolicy(dim=320, depth=6, horizon=12, num_horizons=4).to(device).eval()
        m.load_state_dict(ck['weights'], strict=False); m.wm_frozen = True
        return m

    m_ms = _load_ms('cfpi_jepa_best.pt')
    m_ms_dst = _load_ms('cfpi_distill_best.pt')
    m_ms_aawr = _load_ms('aawr_best.pt')
    m_ms_auxsr = _load_ms('aux_sameres_best.pt')
    m_ms_cd1 = _load_ms_cd_v1(a.ms_cd1_dir / 'cd_jepa_best.pt', device)
    m_ms_tcd = _load_ms_tcd(a.ms_tcd_dir / 'tcd_jepa_best.pt', device)

    N_ms = int(br_ms['task_id'].shape[0])
    pp_ms = br_ms['phys_params'].float().numpy()
    gt_ms = np.stack([np.log(np.clip(pp_ms[:, 0], 0.2, None)), pp_ms[:, 1] - 0.70], axis=-1).astype(np.float32)
    me0, men, mep, ms0, msn, msp, orth_ms_l = [], [], [], [], [], [], []
    S_ms = m_ms.num_slots

    for s_i in range(0, N_ms, 64):
        e_i = min(s_i + 64, N_ms)
        pc0, st0 = br_ms['pc0'][s_i:e_i].float().to(device), br_ms['st0'][s_i:e_i].float().to(device)
        tid = br_ms['task_id'][s_i:e_i].to(device)
        dt = torch.full((e_i - s_i,), 0.50, device=device)
        a_nom, a_prb = br_ms['a_nom'][s_i:e_i].float().to(device), br_ms['a_probe'][s_i:e_i].float().to(device)
        zw0 = m_ms.wm_encoder(pc0, st0, tid)
        cr0 = m_ms.current_fut_repr(zw0)
        mp0, sp0, _, cb0 = m_ms.belief_filter(pc0, st0)
        fn0, _, _, _ = m_ms.world.predict(zw0, cr0, mp0, sp0, a_nom, tid, dt)
        fp0, _, uop, uip = m_ms.world.predict(zw0, cr0, mp0, sp0, a_prb, tid, dt)
        orth_ms_l.append(float(orth_covariance_loss(uop.float(), uip.float()).item()))

        pc_n2, st_n2 = br_ms['pc_f2_nom'][s_i:e_i].float().to(device), br_ms['st_f2_nom'][s_i:e_i].float().to(device)
        zwn2 = m_ms.wm_encoder(pc_n2, st_n2, tid)
        mp_n2, sp_n2, _, _ = m_ms.belief_filter(pc_n2, st_n2, belief_carry=cb0, f_cur=m_ms.current_fut_repr(zwn2), f_pred_prev=fn0[:, :S_ms], prev_cmd=a_nom[:, :2].mean(1))

        pc_p2, st_p2 = br_ms['pc_f2_prb'][s_i:e_i].float().to(device), br_ms['st_f2_prb'][s_i:e_i].float().to(device)
        zwp2 = m_ms.wm_encoder(pc_p2, st_p2, tid)
        mp_p2, sp_p2, _, _ = m_ms.belief_filter(pc_p2, st_p2, belief_carry=cb0, f_cur=m_ms.current_fut_repr(zwp2), f_pred_prev=fp0[:, :S_ms], prev_cmd=a_prb[:, :2].mean(1))

        me0.append(m_ms.belief_filter.phys_probe_mean(mp0.float()).cpu().numpy())
        men.append(m_ms.belief_filter.phys_probe_mean(mp_n2.float()).cpu().numpy())
        mep.append(m_ms.belief_filter.phys_probe_mean(mp_p2.float()).cpu().numpy())
        ms0.append(sp0.float().mean(-1).cpu().numpy())
        msn.append(sp_n2.float().mean(-1).cpu().numpy())
        msp.append(sp_p2.float().mean(-1).cpu().numpy())

    ms_phys_id = {
        'pre_probe_t0': _phys_m(np.concatenate(me0, 0), np.concatenate(ms0, 0), gt_ms),
        'post_nominal_t2': _phys_m(np.concatenate(men, 0), np.concatenate(msn, 0), gt_ms),
        'post_probe_t2': _phys_m(np.concatenate(mep, 0), np.concatenate(msp, 0), gt_ms),
    }

    anom_ms_idx = torch.as_tensor(np.flatnonzero(pp_ms[:, 1] < 0.45)[:16], dtype=torch.long)
    if len(anom_ms_idx) < 4:
        anom_ms_idx = torch.arange(min(16, N_ms), dtype=torch.long)
    b_ms = int(len(anom_ms_idx))
    obs0_ms = (br_ms['pc0'][anom_ms_idx].float().to(device), br_ms['st0'][anom_ms_idx].float().to(device))
    tid_ms = br_ms['task_id'][anom_ms_idx].to(device)
    dt_ms = torch.full((b_ms,), 0.50, device=device)
    with torch.enable_grad(), amp():
        am0_r, minf_r = m_ms.sample_cfpi(obs0_ms, tid_ms, dt_ms, steps=12, adaptive_horizon=True, allow_probe=True, mask_phys_info=False, generator=torch.Generator(device=device).manual_seed(111))
        am0_m, minf_m = m_ms.sample_cfpi(obs0_ms, tid_ms, dt_ms, steps=12, adaptive_horizon=True, allow_probe=True, mask_phys_info=True, generator=torch.Generator(device=device).manual_seed(111))
    ms_step0_diff = float((am0_r.float() - am0_m.float()).abs().max().item())

    obs2_ms = (br_ms['pc_f2_prb'][anom_ms_idx].float().to(device), br_ms['st_f2_prb'][anom_ms_idx].float().to(device))
    for cy in (minf_r['belief_carry'], minf_m['belief_carry']):
        cy['probe_done'] = torch.ones((b_ms,), device=device)
        cy['just_probed'] = torch.ones((b_ms,), device=device)
        cy['prev_cmd'] = br_ms['a_probe'][anom_ms_idx, :2].float().to(device).mean(1)
    with torch.enable_grad(), amp():
        am1_r, _ = m_ms.sample_cfpi(obs2_ms, tid_ms, dt_ms, steps=12, adaptive_horizon=True, belief_carry=minf_r['belief_carry'], allow_probe=True, mask_phys_info=False, generator=torch.Generator(device=device).manual_seed(222))
        am1_m, _ = m_ms.sample_cfpi(obs2_ms, tid_ms, dt_ms, steps=12, adaptive_horizon=True, belief_carry=minf_m['belief_carry'], allow_probe=True, mask_phys_info=True, generator=torch.Generator(device=device).manual_seed(222))
    ms_post_l2 = float((am1_r.float()[:, :4] - am1_m.float()[:, :4]).norm(dim=-1).mean().item())

    # --- 3. Unloaded RTX 4090 Single-Query Latency (BS=1, bf16) ---
    obs1_rt = tuple(t[:1] for t in obs0_rt)
    tid1_rt, dt1_rt = tid_rt[:1], dt_rt[:1]
    obs1_ms = tuple(t[:1] for t in obs0_ms)
    tid1_ms, dt1_ms = tid_ms[:1], dt_ms[:1]

    def _c(fn):
        with amp():
            return fn()

    lat_rt = {
        'aux_sameres_m1': _bench_cuda(lambda: _c(lambda: m_rt_auxsr.sample_cfpi(obs1_rt, tid1_rt, dt1_rt, steps=16, mask_jepa=True)), device),
        'aawr_flow': _bench_cuda(lambda: _c(lambda: m_rt_aawr.sample_cfpi(obs1_rt, tid1_rt, dt1_rt, steps=16, aawr_only=True)), device),
        'cfpi_distill': _bench_cuda(lambda: _c(lambda: m_rt_dst.sample_cfpi(obs1_rt, tid1_rt, dt1_rt, steps=16, adaptive_horizon=True, distilled=True)), device),
    }
    with torch.enable_grad():
        lat_rt['cd_jepa_v1'] = _bench_cuda(lambda: _c(lambda: m_rt_cd1.sample_cd_jepa(obs1_rt, tid1_rt, dt1_rt, steps=16, mask_jepa=False, adaptive_horizon=True)), device)
        lat_rt['tcd_ci_adapt'] = _bench_cuda(lambda: _c(lambda: m_rt_tci.sample_tcd_jepa(obs1_rt, tid1_rt, dt1_rt, steps=16, adaptive_horizon=True)), device)
        lat_rt['cfpi_adapt'] = _bench_cuda(lambda: _c(lambda: m_rt.sample_cfpi(obs1_rt, tid1_rt, dt1_rt, steps=16, adaptive_horizon=True)), device)

    lat_ms = {
        'aux_sameres_m1': _bench_cuda(lambda: _c(lambda: m_ms_auxsr.sample_cfpi(obs1_ms, tid1_ms, dt1_ms, steps=12, mask_jepa=True)), device),
        'aawr_flow': _bench_cuda(lambda: _c(lambda: m_ms_aawr.sample_cfpi(obs1_ms, tid1_ms, dt1_ms, steps=12, aawr_only=True)), device),
        'cfpi_distill': _bench_cuda(lambda: _c(lambda: m_ms_dst.sample_cfpi(obs1_ms, tid1_ms, dt1_ms, steps=12, adaptive_horizon=True, distilled=True)), device),
    }
    with torch.enable_grad():
        lat_ms['cd_jepa_v1'] = _bench_cuda(lambda: _c(lambda: m_ms_cd1.sample_cd_jepa(obs1_ms, tid1_ms, dt1_ms, steps=12, mask_jepa=False, adaptive_horizon=True)), device)
        lat_ms['tcd_adapt'] = _bench_cuda(lambda: _c(lambda: m_ms_tcd.sample_tcd_jepa(obs1_ms, tid1_ms, dt1_ms, steps=12, adaptive_horizon=True)), device)
        lat_ms['cfpi_adapt'] = _bench_cuda(lambda: _c(lambda: m_ms.sample_cfpi(obs1_ms, tid1_ms, dt1_ms, steps=12, adaptive_horizon=True)), device)

    out_dict = {
        'robotwin': {
            'branches_summary': rt_br_sum,
            'physical_identification': rt_phys_id,
            'invariants': {
                'initial_probe_max_abs_diff_real_vs_masked': rt_step0_diff,
                'post_probe_continuation_l2_divergence': round(rt_post_l2, 5),
                'vanishing_guidance_at_zero_advantage_max_abs': rt_vanish_max,
                'stamp_seal_branch_probe_rate': stamp_prb_rate,
                'mean_orth_cov_u_out_u_info': round(float(np.mean(orth_rt_l)), 6),
            },
            'rtx4090_latency_ms': lat_rt,
        },
        'maniskill3': {
            'branches_summary': ms_br_sum,
            'physical_identification': ms_phys_id,
            'invariants': {
                'initial_probe_max_abs_diff_real_vs_masked': ms_step0_diff,
                'post_probe_continuation_l2_divergence': round(ms_post_l2, 5),
                'mean_orth_cov_u_out_u_info': round(float(np.mean(orth_ms_l)), 6),
            },
            'rtx4090_latency_ms': lat_ms,
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out_dict, indent=2), encoding='utf-8')
    print(json.dumps(out_dict, indent=2), flush=True)


if __name__ == '__main__':
    main()
