"""Read-Only Real Data & Neural Feature Extractor for Top-Journal Diverse Visualizations.

Extracts 100% real quantitative arrays from frozen checkpoints (`cfpi_jepa_best.pt`, `cfpi_distill_best.pt`,
`aawr_best.pt`, `aux_sameres_best.pt`), real counterfactual branch datasets (`fit_ms_cfpi_branches.pt`,
`fit_ms_cfpi_onpolicy.pt`, `fit_rt_cfpi_branches.pt`), and all 45+ raw evaluation JSONs (`2,016 + 480` eps).

Strictly read-only on all project weights and raw JSONs. Saves extracted plotting cache to:
  - `logs/results/figures/source_data/rich_visual_data.npz`
  - `logs/results/figures/source_data/rich_visual_meta.json`
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = _pkg_cfg.PACKAGE_ROOT
sys.path.insert(0, str(ROOT / "models"))

from cfpi_jepa import CFPIJEPAManiSkillPolicy, orth_covariance_loss
from eval_rt_cfpi_jepa import load_any_cfpi_or_hist_rt
from summarize_cfpi_stats import (
    _paired_mcnemar_from_vectors,
    aggregate_ms_group,
    aggregate_rt_group,
)

OUT_DIR = ROOT / "logs/results/figures/source_data"


from scipy.stats import binomtest

def paired_diff_ci95(va: np.ndarray, vb: np.ndarray):
    """95% confidence interval for paired binary proportion difference (va - vb) in percentage points."""
    va = np.asarray(va, dtype=np.float64)
    vb = np.asarray(vb, dtype=np.float64)
    n = len(va)
    diff = va - vb  # in {-1, 0, +1}
    mean_d = float(diff.mean())
    se = float(np.sqrt(max(diff.var(ddof=1), 1e-12) / max(n, 1)))
    lo = 100.0 * (mean_d - 1.96 * se)
    hi = 100.0 * (mean_d + 1.96 * se)
    n10 = int(((va == 1) & (vb == 0)).sum())
    n01 = int(((va == 0) & (vb == 1)).sum())
    p_val = float(binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue) if (n10 + n01) > 0 else 1.0
    return {
        "n": int(n),
        "diff_pp": round(100.0 * mean_d, 3),
        "ci95_lo_pp": round(lo, 3),
        "ci95_hi_pp": round(hi, 3),
        "wins": n10,
        "losses": n01,
        "p_mcnemar": p_val,
    }


def pca_2d(x: np.ndarray):
    """Deterministic SVD-based 2D PCA projection."""
    xc = x - x.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    proj = xc @ vt[:2].T
    var_ratio = (s[:2] ** 2) / max(np.sum(s ** 2), 1e-12)
    return proj.astype(np.float32), var_ratio.astype(np.float32)


@torch.no_grad()
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Extract] Running on device: {device}")

    ms_cfpi_dir = _pkg_cfg.MS_CKPT_DIR
    ms_eval_dir = _pkg_cfg.MAIN_RESULTS_DIR / "maniskill3"
    rt_cfpi_dir = _pkg_cfg.RT_CKPT_DIR
    rt_eval_dir = _pkg_cfg.MAIN_RESULTS_DIR / "robotwin"
    abl_dir = ROOT / "logs/results/ablation"

    def load_ms_ckpt(fn: str):
        ck = torch.load(ms_cfpi_dir / fn, map_location=device, weights_only=False)
        m = CFPIJEPAManiSkillPolicy(dim=320, depth=6, horizon=12, num_horizons=4).to(device).eval()
        m.load_state_dict(ck["weights"], strict=False)
        m.wm_frozen = True
        return m

    m_ms = load_ms_ckpt("cfpi_jepa_best.pt")
    m_ms_dst = load_ms_ckpt("cfpi_distill_best.pt")
    m_ms_aawr = load_ms_ckpt("aawr_best.pt")
    m_ms_sr = load_ms_ckpt("aux_sameres_best.pt")

    m_rt, _ = load_any_cfpi_or_hist_rt(str(rt_cfpi_dir / "cfpi_jepa_best.pt"), device)
    m_rt_sr, _ = load_any_cfpi_or_hist_rt(str(rt_cfpi_dir / "aux_sameres_best.pt"), device)

    br_ms = torch.load(ROOT / "data/fit_ms_cfpi_branches.pt",
                       map_location="cpu", weights_only=False)
    op_ms = torch.load(ROOT / "data/fit_ms_cfpi_onpolicy.pt",
                       map_location="cpu", weights_only=False)
    br_rt = torch.load(ROOT / "data/fit_rt_cfpi_branches.pt",
                       map_location="cpu", weights_only=False)

    # ==========================================================================
    # 1. Latent Geometry (`u_out _|_ u_info`), Physical Parity, & VoI Phase Data
    # ==========================================================================
    N_ms = int(br_ms["task_id"].shape[0])
    u_out_ms, u_info_ms = [], []
    est_pre_ms, est_pas_ms, est_act_ms = [], [], []
    sig_pre_ms, sig_pas_ms, sig_act_ms = [], [], []
    reg_pred_ms, aln_pred_ms, q_lcb_ms, dv_prb_ms = [], [], [], []
    S_ms = m_ms.num_slots

    for s_i in range(0, N_ms, 64):
        e_i = min(s_i + 64, N_ms)
        pc0 = br_ms["pc0"][s_i:e_i].float().to(device)
        st0 = br_ms["st0"][s_i:e_i].float().to(device)
        tid = br_ms["task_id"][s_i:e_i].to(device)
        dt = torch.full((e_i - s_i,), 0.50, device=device)
        a_nom = br_ms["a_nom"][s_i:e_i].float().to(device)
        a_prb = br_ms["a_probe"][s_i:e_i].float().to(device)

        zw0 = m_ms.wm_encoder(pc0, st0, tid)
        cr0 = m_ms.current_fut_repr(zw0)
        mp0, sp0, _, cb0 = m_ms.belief_filter(pc0, st0)

        fn0, _, uo_n, ui_n = m_ms.world.predict(zw0, cr0, mp0, sp0, a_nom, tid, dt)
        fp0, _, uo_p, ui_p = m_ms.world.predict(zw0, cr0, mp0, sp0, a_prb, tid, dt)

        # Post-nominal (passive) vs Post-probe (active) belief update
        pc_n2 = br_ms["pc_f2_nom"][s_i:e_i].float().to(device)
        st_n2 = br_ms["st_f2_nom"][s_i:e_i].float().to(device)
        zwn2 = m_ms.wm_encoder(pc_n2, st_n2, tid)
        mp_n2, sp_n2, _, _ = m_ms.belief_filter(
            pc_n2, st_n2, belief_carry=cb0, f_cur=m_ms.current_fut_repr(zwn2),
            f_pred_prev=fn0[:, :S_ms], prev_cmd=a_nom[:, :2].mean(1)
        )

        pc_p2 = br_ms["pc_f2_prb"][s_i:e_i].float().to(device)
        st_p2 = br_ms["st_f2_prb"][s_i:e_i].float().to(device)
        zwp2 = m_ms.wm_encoder(pc_p2, st_p2, tid)
        mp_p2, sp_p2, _, _ = m_ms.belief_filter(
            pc_p2, st_p2, belief_carry=cb0, f_cur=m_ms.current_fut_repr(zwp2),
            f_pred_prev=fp0[:, :S_ms], prev_cmd=a_prb[:, :2].mean(1)
        )

        # Evaluate decision quantities on neutral pre-probe belief (for VoI phase diagram)
        sp_prior = torch.ones_like(sp0) * 0.88
        mp_prior = torch.zeros_like(mp0)
        _, _, uo_0, ui_0 = m_ms.world.predict(zw0, cr0, mp_prior, sp_prior, a_prb, tid, dt)
        dq = m_ms.world.evaluate_decision_quantities(zw0, mp_prior, sp_prior, fp0, cr0, uo_0, ui_0, tid)
        qp = torch.sigmoid(dq["q_ens"][..., :3])
        ql = qp.mean(1) - 0.30 * qp.std(1, unbiased=False)

        # Also evaluate `u_info` with updated belief so physical separation is captured cleanly
        _, _, uo_post, ui_post = m_ms.world.predict(zwn2, m_ms.current_fut_repr(zwn2), mp_n2, sp_n2, a_nom, tid, dt)
        u_out_ms.append(uo_post.mean(dim=1).cpu().numpy())
        u_info_ms.append(ui_post.mean(dim=1).cpu().numpy())

        est_pre_ms.append(m_ms.belief_filter.phys_probe_mean(mp0).cpu().numpy())
        est_pas_ms.append(m_ms.belief_filter.phys_probe_mean(mp_n2).cpu().numpy())
        est_act_ms.append(m_ms.belief_filter.phys_probe_mean(mp_p2).cpu().numpy())
        sig_pre_ms.append(sp0.mean(-1).cpu().numpy())
        sig_pas_ms.append(sp_n2.mean(-1).cpu().numpy())
        sig_act_ms.append(sp_p2.mean(-1).cpu().numpy())
        reg_pred_ms.append(dq["regret_psi"].cpu().numpy())
        aln_pred_ms.append(dq["align_cost"].cpu().numpy())
        dv_prb_ms.append(dq["dv_probe"].cpu().numpy())
        q_lcb_ms.append(ql.cpu().numpy())

    u_out_ms = np.concatenate(u_out_ms, axis=0)    # [960, 32]
    u_info_ms = np.concatenate(u_info_ms, axis=0)  # [960, 32]
    pp_ms = br_ms["phys_params"].float().numpy()
    gt_ms = np.stack([np.log(np.clip(pp_ms[:, 0], 0.2, None)), pp_ms[:, 1] - 0.70], axis=-1).astype(np.float32)

    # Same for RoboTwin (N=171)
    N_rt = int(br_rt["task_id"].shape[0])
    u_out_rt, u_info_rt = [], []
    est_pre_rt, est_pas_rt, est_act_rt = [], [], []
    reg_pred_rt, aln_pred_rt, dv_prb_rt = [], [], []
    S_rt = m_rt.num_slots

    for s_i in range(0, N_rt, 32):
        e_i = min(s_i + 32, N_rt)
        pc0, dg0, dc0, st0 = (br_rt[k][s_i:e_i].float().to(device) for k in ("pc0", "dg0", "dc0", "st0"))
        tid = br_rt["task_id"][s_i:e_i].to(device)
        dt = torch.full((e_i - s_i,), 0.50, device=device)
        a_nom = br_rt["a_nom"][s_i:e_i].float().to(device)
        a_prb = br_rt["a_probe"][s_i:e_i].float().to(device)

        _, zw0, _, _ = m_rt._encode_obs((pc0, dg0, dc0, st0), tid, dt, use_wm=True)
        cr0 = m_rt.current_fut_repr(zw0)
        mp0, sp0, _, cb0 = m_rt.belief_filter(pc0, st0)
        fn0, _, _, _ = m_rt.world.predict(zw0, cr0, mp0, sp0, a_nom, tid, dt)
        fp0, _, uo_p, ui_p = m_rt.world.predict(zw0, cr0, mp0, sp0, a_prb, tid, dt)

        pc_n2, dg_n2, dc_n2, st_n2 = (br_rt[k][s_i:e_i].float().to(device) for k in ("pc_f2_nom", "dg_f2_nom", "dc_f2_nom", "st_f2_nom"))
        _, zwn2, _, _ = m_rt._encode_obs((pc_n2, dg_n2, dc_n2, st_n2), tid, dt, use_wm=True)
        mp_n2, sp_n2, _, _ = m_rt.belief_filter(
            pc_n2, st_n2, belief_carry=cb0, f_cur=m_rt.current_fut_repr(zwn2),
            f_pred_prev=fn0[:, :S_rt], prev_cmd=a_nom[:, :2].mean(1)
        )

        pc_p2, dg_p2, dc_p2, st_p2 = (br_rt[k][s_i:e_i].float().to(device) for k in ("pc_f2_prb", "dg_f2_prb", "dc_f2_prb", "st_f2_prb"))
        _, zwp2, _, _ = m_rt._encode_obs((pc_p2, dg_p2, dc_p2, st_p2), tid, dt, use_wm=True)
        mp_p2, sp_p2, _, _ = m_rt.belief_filter(
            pc_p2, st_p2, belief_carry=cb0, f_cur=m_rt.current_fut_repr(zwp2),
            f_pred_prev=fp0[:, :S_rt], prev_cmd=a_prb[:, :2].mean(1)
        )

        sp_prior = torch.ones_like(sp0) * 0.88
        mp_prior = torch.zeros_like(mp0)
        _, _, uo_0, ui_0 = m_rt.world.predict(zw0, cr0, mp_prior, sp_prior, a_prb, tid, dt)
        dq = m_rt.world.evaluate_decision_quantities(zw0, mp_prior, sp_prior, fp0, cr0, uo_0, ui_0, tid)

        _, _, uo_post, ui_post = m_rt.world.predict(zwn2, m_rt.current_fut_repr(zwn2), mp_n2, sp_n2, a_nom, tid, dt)
        u_out_rt.append(uo_post.mean(dim=1).cpu().numpy())
        u_info_rt.append(ui_post.mean(dim=1).cpu().numpy())

        est_pre_rt.append(m_rt.belief_filter.phys_probe_mean(mp0).cpu().numpy())
        est_pas_rt.append(m_rt.belief_filter.phys_probe_mean(mp_n2).cpu().numpy())
        est_act_rt.append(m_rt.belief_filter.phys_probe_mean(mp_p2).cpu().numpy())
        reg_pred_rt.append(dq["regret_psi"].cpu().numpy())
        aln_pred_rt.append(dq["align_cost"].cpu().numpy())
        dv_prb_rt.append(dq["dv_probe"].cpu().numpy())

    u_out_rt = np.concatenate(u_out_rt, axis=0)    # [171, 32]
    u_info_rt = np.concatenate(u_info_rt, axis=0)  # [171, 32]
    pp_rt = br_rt["phys_params"].float().numpy()
    gt_rt = np.stack([np.log(np.clip(pp_rt[:, 0], 0.2, None)), pp_rt[:, 1] - 0.70], axis=-1).astype(np.float32)

    # 64x64 correlation matrix of [u_out ; u_info]
    u_joint_rt = np.concatenate([u_out_rt, u_info_rt], axis=1)
    std_rt = np.std(u_joint_rt, axis=0, keepdims=True) + 1e-6
    zn_rt = (u_joint_rt - u_joint_rt.mean(axis=0, keepdims=True)) / std_rt
    corr64_rt = (zn_rt.T @ zn_rt) / max(len(zn_rt) - 1, 1)

    u_joint_ms = np.concatenate([u_out_ms, u_info_ms], axis=1)
    std_ms = np.std(u_joint_ms, axis=0, keepdims=True) + 1e-6
    zn_ms = (u_joint_ms - u_joint_ms.mean(axis=0, keepdims=True)) / std_ms
    corr64_ms = (zn_ms.T @ zn_ms) / max(len(zn_ms) - 1, 1)

    # 2D PCA embeddings of `u_out` and `u_info` on MS (N=960)
    u_out_pca_ms, u_out_var_ms = pca_2d(u_out_ms)
    u_info_pca_ms, u_info_var_ms = pca_2d(u_info_ms)

    # ==========================================================================
    # 2. Real ODE Flow-Matching Vector Field & Denoising Trajectories (`Fig. 8`)
    # ==========================================================================
    N_op = int(op_ms["task_id"].shape[0])
    pc_op = op_ms["pc0"].float().to(device)
    st_op = op_ms["st0"].float().to(device)
    tid_op = op_ms["task_id"].to(device)
    af_op = op_ms["a_fail"].float().to(device)
    ar_op = op_ms["a_rec_opt"].float().to(device)
    dt_op = torch.full((N_op,), 0.50, device=device)

    # Compute JEPA bifurcation gate `gamma_JEPA` & Q gap across all 695 on-policy pairs
    q_fail_all, q_rec_all, u_dist_all, gamma_all = [], [], [], []
    for s_i in range(0, N_op, 64):
        e_i = min(s_i + 64, N_op)
        zw = m_ms.wm_encoder(pc_op[s_i:e_i], st_op[s_i:e_i], tid_op[s_i:e_i])
        cr = m_ms.current_fut_repr(zw)
        mp, sp, _, _ = m_ms.belief_filter(pc_op[s_i:e_i], st_op[s_i:e_i])
        ff, _, uo_f, ui_f = m_ms.world.predict(zw, cr, mp, sp, af_op[s_i:e_i], tid_op[s_i:e_i], dt_op[s_i:e_i])
        fr, _, uo_r, ui_r = m_ms.world.predict(zw, cr, mp, sp, ar_op[s_i:e_i], tid_op[s_i:e_i], dt_op[s_i:e_i])
        dq_f = m_ms.world.evaluate_decision_quantities(zw, mp, sp, ff, cr, uo_f, ui_f, tid_op[s_i:e_i])
        dq_r = m_ms.world.evaluate_decision_quantities(zw, mp, sp, fr, cr, uo_r, ui_r, tid_op[s_i:e_i])
        qf = torch.sigmoid(dq_f["q_ens"][..., 0]).mean(1)
        qr = torch.sigmoid(dq_r["q_ens"][..., 0]).mean(1)
        ud = (uo_r - uo_f).norm(dim=-1).mean(dim=-1)
        gam = (((qr - qf) / 0.18).clamp(0.0, 1.2) * torch.tanh(ud / 0.55)).clamp(0.0, 1.0)
        q_fail_all.append(qf.cpu().numpy())
        q_rec_all.append(qr.cpu().numpy())
        u_dist_all.append(ud.cpu().numpy())
        gamma_all.append(gam.cpu().numpy())

    q_fail_all = np.concatenate(q_fail_all)
    q_rec_all = np.concatenate(q_rec_all)
    u_dist_all = np.concatenate(u_dist_all)
    gamma_all = np.concatenate(gamma_all)

    # Pick a clear high-bifurcation StackCube state for 2D Flow Plane & 3D Workspace Rollout
    sep_norm = (ar_op - af_op).reshape(N_op, -1).norm(dim=-1).cpu().numpy()
    cand_scores = gamma_all * sep_norm * ((op_ms["task_id"].numpy() == 0).astype(np.float32) + 0.2)
    hero_idx = int(np.argmax(cand_scores))
    print(f"[Extract] Selected hero failure-recovery state idx={hero_idx}, gamma={gamma_all[hero_idx]:.3f}, sep={sep_norm[hero_idx]:.3f}")

    a_f1 = af_op[hero_idx]   # [12, 4]
    a_r1 = ar_op[hero_idx]   # [12, 4]
    center_a = 0.5 * (a_f1 + a_r1)
    d1 = (a_r1 - a_f1).reshape(-1)
    e1 = d1 / d1.norm().clamp(min=1e-6)
    g_orth = torch.Generator(device=device).manual_seed(20261209)
    r_vec = torch.randn(d1.shape, device=device, generator=g_orth)
    r_vec = r_vec - (r_vec @ e1) * e1
    e2 = r_vec / r_vec.norm().clamp(min=1e-6)
    half_span = float(0.5 * d1.norm().item())

    # Encode hero state context for real neural flow evaluation (matching `train_ms_cfpi_jepa.py#L436-L449`)
    pc_h = pc_op[hero_idx:hero_idx + 1]
    st_h = st_op[hero_idx:hero_idx + 1]
    tid_h = tid_op[hero_idx:hero_idx + 1]
    dt_h = dt_op[hero_idx:hero_idx + 1]
    z_pol_h = m_ms.encoder(pc_h, st_h, tid_h)
    mp_h_r, sp_h_r, _, _ = m_ms.belief_filter(pc_h, st_h)
    is_an_h = float(((op_ms["phys_params"][hero_idx, 1] < 0.50) | (op_ms["phys_params"][hero_idx, 0] > 1.30)).item())
    mp_h = is_an_h * mp_h_r
    sp_h = 1.0 - is_an_h * (1.0 - sp_h_r)
    ph_h = is_an_h * m_ms.belief_filter.phys_probe_mean(mp_h_r.float())
    qd_h = m_ms._extract_qdot_prev(st_h)
    cue_h = m_ms.compute_contact_cue(pc_h, st_h)
    km_h = torch.tensor([2 if float(op_ms["align_cost"][hero_idx]) >= 0.22 else 3], device=device, dtype=torch.long)
    pf_h = torch.tensor([0], device=device, dtype=torch.long)

    # Evaluate 15x15 2D vector field slice at bridge midpoint tau = 0.35
    gx = np.linspace(-1.45 * half_span, 1.45 * half_span, 15, dtype=np.float32)
    gy = np.linspace(-1.35 * half_span, 1.35 * half_span, 15, dtype=np.float32)
    GX, GY = np.meshgrid(gx, gy)
    pts_flat = (
        center_a.reshape(1, -1)
        + torch.from_numpy(GX.reshape(-1, 1)).to(device) * e1.unsqueeze(0)
        + torch.from_numpy(GY.reshape(-1, 1)).to(device) * e2.unsqueeze(0)
    ).reshape(-1, 12, 4)
    B_g = pts_flat.shape[0]
    tau_g = torch.full((B_g,), 0.35, device=device)

    v_base_g = m_ms.dit.forward_base(pts_flat, tau_g, z_pol_h.expand(B_g, -1, -1), dt_h.expand(B_g))
    v_cfpi_g, dv_res_g = m_ms.dit.forward_vel(
        pts_flat, tau_g, z_pol_h.expand(B_g, -1, -1), dt_h.expand(B_g),
        use_cfpi=True, mu_psi=mp_h.expand(B_g, -1), sigma_psi=sp_h.expand(B_g, -1),
        phys_hat=ph_h.expand(B_g, -1), k_mode=km_h.expand(B_g), probe_flag=pf_h.expand(B_g),
        qdot_prev=qd_h.expand(B_g, -1), contact_cue=cue_h.expand(B_g, -1), return_res=True,
    )
    z_sr_h = m_ms_sr.encoder(pc_h, st_h, tid_h)
    v_sr_g = m_ms_sr.dit.forward_base(pts_flat, tau_g, z_sr_h.expand(B_g, -1, -1), dt_h.expand(B_g))

    def proj_vel(v_t):
        vf = v_t.reshape(B_g, -1)
        vx = (vf @ e1).cpu().numpy().reshape(GX.shape)
        vy = (vf @ e2).cpu().numpy().reshape(GY.shape)
        return vx, vy

    v_base_u, v_base_v = proj_vel(v_base_g)
    v_cfpi_u, v_cfpi_v = proj_vel(v_cfpi_g)
    dv_res_u, dv_res_v = proj_vel(dv_res_g)
    v_sr_u, v_sr_v = proj_vel(v_sr_g)

    # Integrate K=16 real Euler bridge trajectories from tau_0 = 0.60 -> 0.0 starting from corrupted anchors x_tilde_0.60
    K_tr = 16
    S_steps = 12
    tau_start = 0.60
    taus = torch.linspace(tau_start, 0.0, S_steps + 1, device=device)
    dt_step = tau_start / S_steps
    gen_tr = torch.Generator(device=device).manual_seed(20260808)
    eps_k = torch.randn((K_tr, 12, 4), device=device, generator=gen_tr)
    eta_k = torch.linspace(0.45, 0.80, K_tr, device=device).view(K_tr, 1, 1)
    a_corr_k = (1.0 - eta_k) * a_r1.unsqueeze(0) + eta_k * a_f1.unsqueeze(0)
    x_init = (1.0 - tau_start) * a_corr_k + tau_start * eps_k

    def rollout_ode(mode: str):
        x = x_init.clone()
        xs = [x.clone()]
        for si in range(S_steps):
            t_cur = taus[si].expand(K_tr)
            if mode == "base":
                v = m_ms.dit.forward_base(x, t_cur, z_pol_h.expand(K_tr, -1, -1), dt_h.expand(K_tr))
            elif mode == "sameres":
                v = m_ms_sr.dit.forward_base(x, t_cur, z_sr_h.expand(K_tr, -1, -1), dt_h.expand(K_tr))
            elif mode == "aawr":
                z_aw = m_ms_aawr.encoder(pc_h, st_h, tid_h)
                v = m_ms_aawr.dit.forward_vel(
                    x, t_cur, z_aw.expand(K_tr, -1, -1), dt_h.expand(K_tr),
                    use_cfpi=True, mu_psi=torch.zeros_like(mp_h).expand(K_tr, -1),
                    sigma_psi=torch.ones_like(sp_h).expand(K_tr, -1),
                    phys_hat=torch.zeros_like(ph_h).expand(K_tr, -1),
                    k_mode=km_h.expand(K_tr), probe_flag=pf_h.expand(K_tr),
                    qdot_prev=qd_h.expand(K_tr, -1), contact_cue=cue_h.expand(K_tr, -1),
                )
            elif mode == "cfpi":
                v = m_ms.dit.forward_vel(
                    x, t_cur, z_pol_h.expand(K_tr, -1, -1), dt_h.expand(K_tr),
                    use_cfpi=True, mu_psi=mp_h.expand(K_tr, -1), sigma_psi=sp_h.expand(K_tr, -1),
                    phys_hat=ph_h.expand(K_tr, -1), k_mode=km_h.expand(K_tr), probe_flag=pf_h.expand(K_tr),
                    qdot_prev=qd_h.expand(K_tr, -1), contact_cue=cue_h.expand(K_tr, -1),
                )
            x = x + dt_step * v
            xs.append(x.clone())
        stk = torch.stack(xs, dim=1)  # [K_tr, S+1, 12, 4]
        rel = stk.reshape(K_tr, S_steps + 1, -1) - center_a.reshape(1, 1, -1)
        px = (rel @ e1).cpu().numpy()
        py = (rel @ e2).cpu().numpy()
        return np.stack([px, py], axis=-1), stk[:, -1].cpu().numpy()

    traj2d_base, end_base = rollout_ode("base")
    traj2d_sr, end_sr = rollout_ode("sameres")
    traj2d_aawr, end_aawr = rollout_ode("aawr")
    traj2d_cfpi, end_cfpi = rollout_ode("cfpi")

    # Batch of B_b=128 high-bifurcation states: track corrupted-bridge recovery error `||a0_hat(x_tilde_tau) - a_rec*||_2`
    # across tau in [0.80 -> 0.18] AND velocity norm schedules over full ODE tau in [1.0 -> 0.0]
    top128 = np.argsort(-gamma_all)[:128]
    idx128 = torch.as_tensor(top128, dtype=torch.long, device=device)
    pc_b, st_b, tid_b = pc_op[idx128], st_op[idx128], tid_op[idx128]
    af_b, ar_b = af_op[idx128], ar_op[idx128]
    dt_b = torch.full((128,), 0.50, device=device)
    zp_b = m_ms.encoder(pc_b, st_b, tid_b)
    zsr_b = m_ms_sr.encoder(pc_b, st_b, tid_b)
    zaw_b = m_ms_aawr.encoder(pc_b, st_b, tid_b)
    zw_b = m_ms.wm_encoder(pc_b, st_b, tid_b)
    cr_b = m_ms.current_fut_repr(zw_b)
    mp_b_r, sp_b_r, _, _ = m_ms.belief_filter(pc_b, st_b)
    is_an_b = ((op_ms["phys_params"][top128, 1] < 0.50) | (op_ms["phys_params"][top128, 0] > 1.30)).float().to(device).view(128, 1)
    mp_b = is_an_b * mp_b_r
    sp_b = 1.0 - is_an_b * (1.0 - sp_b_r)
    ph_b = is_an_b * m_ms.belief_filter.phys_probe_mean(mp_b_r.float())
    qd_b = m_ms._extract_qdot_prev(st_b)
    cue_b = m_ms.compute_contact_cue(pc_b, st_b)
    km_b = torch.where(op_ms["align_cost"][top128].to(device) >= 0.22,
                       torch.full((128,), 2, device=device, dtype=torch.long),
                       torch.full((128,), 3, device=device, dtype=torch.long))
    pf_b = torch.zeros((128,), device=device, dtype=torch.long)

    g_b = torch.Generator(device=device).manual_seed(20261124)
    eps_128 = torch.randn((128, 12, 4), device=device, generator=g_b)
    a_corr_128 = 0.38 * ar_b + 0.62 * af_b
    taus_full = torch.linspace(1.0, 0.0, S_steps + 1, device=device)
    taus_bridge = torch.linspace(0.82, 0.18, S_steps + 1, device=device)

    err_curves = {k: [] for k in ("base", "sameres", "aawr", "cfpi_tcd0", "cfpi_distill")}
    dv_curves = {"stage2_adapter": [], "midpoint_distill": [], "riem_window": []}
    zp_dst = m_ms_dst.encoder(pc_b, st_b, tid_b)

    # 1) Corrupted-anchor counterfactual bridge redirection error across tau_bridge in [0.82 -> 0.18]
    for si in range(S_steps + 1):
        tf = float(taus_bridge[si].item())
        tc = taus_bridge[si].expand(128)
        xt = (1.0 - tf) * a_corr_128 + tf * eps_128
        vb_base = m_ms.dit.forward_base(xt, tc, zp_b, dt_b)
        vb_sr = m_ms_sr.dit.forward_base(xt, tc, zsr_b, dt_b)
        vb_aw = m_ms_aawr.dit.forward_vel(
            xt, tc, zaw_b, dt_b, use_cfpi=True,
            mu_psi=torch.zeros_like(mp_b), sigma_psi=torch.ones_like(sp_b),
            phys_hat=torch.zeros_like(ph_b), k_mode=km_b, probe_flag=pf_b,
            qdot_prev=qd_b, contact_cue=cue_b,
        )
        vb_cf, _ = m_ms.dit.forward_vel(
            xt, tc, zp_b, dt_b, use_cfpi=True,
            mu_psi=mp_b, sigma_psi=sp_b, phys_hat=ph_b, k_mode=km_b, probe_flag=pf_b,
            qdot_prev=qd_b, contact_cue=cue_b, return_res=True,
        )
        vb_ds = m_ms_dst.dit.forward_vel(
            xt, tc, zp_dst, dt_b, use_cfpi=True,
            mu_psi=mp_b, sigma_psi=sp_b, phys_hat=ph_b, k_mode=km_b, probe_flag=pf_b,
            qdot_prev=qd_b, contact_cue=cue_b,
        )
        if tf <= 0.501:
            a0_e = (xt + tf * vb_ds).clamp(-1.0, 1.0)
            ev_m = m_ms_dst.world.evaluate_modes_nograd(
                zw_b, mp_b, sp_b, cr_b, m_ms_dst.belief_filter,
                a0_e, tid_b, dt_b, km_b, pf_b, qd_b, m_ms_dst.arm_mask,
            )
            dv_am = m_ms_dst.dit.amortized(xt, a0_e, tc, zp_dst, mp_b, sp_b, km_b, pf_b, qd_b, ev_m["fb_sum"])
            tn = np.clip((tf - 0.08) / 0.80, 0.0, 1.0)
            vb_ds = vb_ds + float(np.sin(np.pi * tn)) * torch.tanh(ev_m["delta_cf"].view(128, 1, 1) / 0.065) * dv_am

        for k_e, v_cur in [("base", vb_base), ("sameres", vb_sr), ("aawr", vb_aw), ("cfpi_tcd0", vb_cf), ("cfpi_distill", vb_ds)]:
            a0_h = (xt + tf * v_cur).clamp(-1.0, 1.0)
            err_curves[k_e].append((a0_h - ar_b).norm(dim=-1).mean(dim=-1).cpu().numpy())

    for k_e in err_curves:
        err_curves[k_e] = np.stack(err_curves[k_e], axis=1)  # [128, 13]

    # 2) Full ODE velocity norm schedules across tau in [1.0 -> 0.0] starting from pure noise x_1 ~ N(0, I)
    xb_ode = eps_128.clone()
    fb_mid, dcf_mid = None, None
    for si in range(S_steps):
        tf = float(taus_full[si].item())
        tc = taus_full[si].expand(128)
        vb, dv_s2 = m_ms_dst.dit.forward_vel(
            xb_ode, tc, zp_dst, dt_b, use_cfpi=True,
            mu_psi=mp_b, sigma_psi=sp_b, phys_hat=ph_b, k_mode=km_b, probe_flag=pf_b,
            qdot_prev=qd_b, contact_cue=cue_b, return_res=True,
        )
        dv_curves["stage2_adapter"].append(dv_s2.norm(dim=(1, 2)).cpu().numpy())
        tn = np.clip((tf - 0.08) / 0.80, 0.0, 1.0)
        dv_curves["riem_window"].append(float(0.14 * np.sin(np.pi * tn)))
        a0_e = (xb_ode + tf * vb).clamp(-1.0, 1.0)
        if si == S_steps // 2:
            ev_m = m_ms_dst.world.evaluate_modes_nograd(
                zw_b, mp_b, sp_b, cr_b, m_ms_dst.belief_filter,
                a0_e, tid_b, dt_b, km_b, pf_b, qd_b, m_ms_dst.arm_mask,
            )
            fb_mid, dcf_mid = ev_m["fb_sum"], ev_m["delta_cf"]
        if fb_mid is not None and tf <= 0.501:
            dv_am = m_ms_dst.dit.amortized(xb_ode, a0_e, tc, zp_dst, mp_b, sp_b, km_b, pf_b, qd_b, fb_mid)
            dv_eff = float(np.sin(np.pi * tn)) * torch.tanh(dcf_mid.view(128, 1, 1) / 0.065) * dv_am
            vb = vb + dv_eff
            dv_curves["midpoint_distill"].append(dv_eff.norm(dim=(1, 2)).cpu().numpy())
        else:
            dv_curves["midpoint_distill"].append(np.zeros(128, dtype=np.float32))
        xb_ode = xb_ode + (1.0 / S_steps) * vb
    taus = taus_bridge

    # ==========================================================================
    # 3. Real 3D Point-Cloud & Decoded 3D TCP Action Trajectories (`Fig. 7`)
    # ==========================================================================
    # 3A: ManiSkill3 Hero Heavy-Slip StackCube 3D Point Cloud + 3D TCP Trajectories
    ms_pc_3d = pc_op[hero_idx, -1].cpu().numpy()   # [512, 6] (x,y,z,r,g,b)
    ms_tcp0 = st_op[hero_idx, -1, 18:21].cpu().numpy()
    ms_goal = st_op[hero_idx, -1, 25:28].cpu().numpy()
    # Decode 12-step Cartesian delta chunks (scale=0.065 m per normalized unit, from `cfpi_jepa.py#L170`)
    def decode_ms_tcp(act_chunk_np):
        deltas = act_chunk_np[:, :3] * 0.065
        return np.vstack([ms_tcp0[None, :], ms_tcp0[None, :] + np.cumsum(deltas, axis=0)])

    ms_tcp_fail = decode_ms_tcp(a_f1.cpu().numpy())
    ms_tcp_rec_gt = decode_ms_tcp(a_r1.cpu().numpy())
    ms_tcp_cfpi = decode_ms_tcp(end_cfpi.mean(axis=0))
    ms_tcp_aawr = decode_ms_tcp(end_aawr.mean(axis=0))
    ms_tcp_sr = decode_ms_tcp(end_sr.mean(axis=0))

    # 3B: RoboTwin Bimanual `handover_block` 3D Point Cloud + Clock-Confused vs Clock-Reanchored Action Chunks
    ho_indices = np.flatnonzero(br_rt["task_id"].numpy() == 0)
    # Choose a mid-phase handover state with phase clock `st[44]` near 0.45-0.55
    ho_clocks = br_rt["st0"][ho_indices, -1, 44].numpy()
    rt_hero_idx = int(ho_indices[np.argmin(np.abs(ho_clocks - 0.48))])
    rt_pc_3d = br_rt["pc0"][rt_hero_idx, -1].float().numpy()  # [1536, 7]
    rt_st_seq = br_rt["st0"][rt_hero_idx:rt_hero_idx + 1].float().to(device)
    rt_pc_seq = br_rt["pc0"][rt_hero_idx:rt_hero_idx + 1].float().to(device)
    rt_dg_seq = br_rt["dg0"][rt_hero_idx:rt_hero_idx + 1].float().to(device)
    rt_dc_seq = br_rt["dc0"][rt_hero_idx:rt_hero_idx + 1].float().to(device)
    rt_tid1 = br_rt["task_id"][rt_hero_idx:rt_hero_idx + 1].to(device)
    rt_dt1 = torch.tensor([0.50], device=device)

    # Fit local empirical Jacobian d(tip_L, tip_R) / d(q) across `handover_block` transitions in `fit_rt_cfpi_branches.pt`
    st_ho_all = br_rt["st0"][ho_indices].float()
    st_ho_f2 = br_rt["st_f2_nom"][ho_indices].float()
    dq_ho = (st_ho_f2[:, -1, :14] - st_ho_all[:, -1, :14]).numpy()
    tips_t0 = m_rt.belief_filter.compute_public_tips(st_ho_all[:, -1:].to(device))
    tips_t2 = m_rt.belief_filter.compute_public_tips(st_ho_f2[:, -1:].to(device))
    dtip_L = (tips_t2[0].squeeze(1) - tips_t0[0].squeeze(1)).cpu().numpy()
    dtip_R = (tips_t2[1].squeeze(1) - tips_t0[1].squeeze(1)).cpu().numpy()
    J_L, _, _, _ = np.linalg.lstsq(dq_ho + 1e-5 * np.eye(len(dq_ho), 14), dtip_L, rcond=None)  # [14, 3]
    J_R, _, _, _ = np.linalg.lstsq(dq_ho + 1e-5 * np.eye(len(dq_ho), 14), dtip_R, rcond=None)  # [14, 3]

    # Sample real action chunks from `Aux-SameRes`, `Future-Aux` (base), and `ClockFreeRecoveryFlowBranch` (`st[44]<-0.35`)
    g_rt1 = torch.Generator(device=device).manual_seed(202612)
    act_rt_sr, _ = m_rt_sr.sample_cfpi((rt_pc_seq, rt_dg_seq, rt_dc_seq, rt_st_seq), rt_tid1, rt_dt1,
                                       steps=16, mask_jepa=True, generator=g_rt1)
    g_rt2 = torch.Generator(device=device).manual_seed(202612)
    act_rt_rec = m_rt.sample_recovery_flow((rt_pc_seq, rt_dg_seq, rt_dc_seq, rt_st_seq), rt_tid1,
                                           steps=16, generator=g_rt2)
    act_rt_nom = br_rt["a_nom"][rt_hero_idx].float().numpy()

    tipL0 = tips_t0[0][np.where(ho_indices == rt_hero_idx)[0][0], 0].cpu().numpy()
    tipR0 = tips_t0[1][np.where(ho_indices == rt_hero_idx)[0][0], 0].cpu().numpy()

    def decode_rt_tip(act16_np, tip0, J_mat):
        # Joint delta scale per chunk step (~0.18 rad scale across 2-step calibration)
        step_3d = (act16_np @ J_mat) * 0.14
        return np.vstack([tip0[None, :], tip0[None, :] + np.cumsum(step_3d, axis=0)])

    rt_tipL_sr = decode_rt_tip(act_rt_sr[0].float().cpu().numpy(), tipL0, J_L)
    rt_tipL_rec = decode_rt_tip(act_rt_rec[0].float().cpu().numpy(), tipL0, J_L)
    rt_tipL_nom = decode_rt_tip(act_rt_nom, tipL0, J_L)
    rt_tipR_rec = decode_rt_tip(act_rt_rec[0].float().cpu().numpy(), tipR0, J_R)

    # ==========================================================================
    # 4. Suite x Method Heatmap, Radar Matrix, Paired Forest CIs, & OOD Grid
    # ==========================================================================
    ms_files = [(fp.stem, json.loads(fp.read_text(encoding="utf-8"))) for fp in sorted(ms_eval_dir.glob("eval_*.json"))]
    rt_files = [(fp.stem, json.loads(fp.read_text(encoding="utf-8"))) for fp in sorted(rt_eval_dir.glob("*.json"))]
    abl_ms_files = [(fp.stem, json.loads(fp.read_text(encoding="utf-8"))) for fp in sorted((abl_dir / "maniskill3").glob("eval_*.json"))]
    abl_rt_files = [(fp.stem, json.loads(fp.read_text(encoding="utf-8"))) for fp in sorted((abl_dir / "robotwin").glob("*.json"))]

    # Paired Forest Plot effects (10 key scientific comparisons across MS & RT)
    ms_abl_ord = [
        "aux_m1", "aux_sameres_m1", "aawr_flow", "cfpi_fix_noguide", "cfpi_fix_m1",
        "cfpi_noprobe_noguide", "cfpi_noprobe", "cfpi_passive_belief", "cfpi_probe_mask",
        "cfpi_adapt_noguide", "cfpi_adapt", "cfpi_uncapped_voi", "cfpi_distill",
    ]
    _, vec_ms_all = aggregate_ms_group([d for _, d in abl_ms_files], ms_abl_ord)
    _, vec_ms_std = aggregate_ms_group([d for nm, d in abl_ms_files if any(x in nm for x in ("dev48_", "indep48_", "res48_"))], ms_abl_ord)
    _, vec_ms_c48 = aggregate_ms_group([d for nm, d in abl_ms_files if "confirm48_" in nm], ms_abl_ord)

    rt_main_ord = [
        "aux_m1", "aux_sameres_m1", "aawr_flow", "dynaguide_m1", "fwm_m1", "bcp_adapt",
        "tcd_ci_adapt", "cfpi_fix_m1", "cfpi_noprobe", "cfpi_probe_mask", "cfpi_adapt", "cfpi_distill",
    ]
    _, vec_rt_400 = aggregate_rt_group([d for nm, d in rt_files if not nm.startswith("suiteG_")], rt_main_ord)
    _, vec_rt_d71 = aggregate_rt_group([d for nm, d in rt_files if nm.startswith("suiteD_")], rt_main_ord)
    _, vec_rt_c243 = aggregate_rt_group([d for nm, d in rt_files if nm.startswith(("suiteE_", "suiteF_", "suiteG_"))], rt_main_ord)

    rt_abl_ord = [
        "aux_m1", "aux_sameres_m1", "aawr_flow", "cfpi_adapt_noguide_norec", "cfpi_adapt_norec",
        "cfpi_adapt_noguide", "cfpi_adapt", "cfpi_passive_belief", "cfpi_distill",
    ]
    _, vec_rt_d71_abl = aggregate_rt_group([d for nm, d in abl_rt_files if nm.startswith("suiteD_")], rt_abl_ord)
    _, vec_rt_rep195 = aggregate_rt_group([d for _, d in abl_rt_files if not _ .startswith("suiteC_")], rt_abl_ord)

    forest_specs = [
        ("Train-Time Policy Improv. (MS 2,016)", "CFPI-Fix† (tcd=0) vs. Base Trunk", vec_ms_all["cfpi_fix_noguide"], vec_ms_all["aux_m1"]),
        ("Train-Time Policy Improv. (MS 2,016)", "CFPI-Fix† (tcd=0) vs. Aux-SameRes", vec_ms_all["cfpi_fix_noguide"], vec_ms_all["aux_sameres_m1"]),
        ("Train-Time Policy Improv. (MS 2,016)", "CFPI+k*† (tcd=0) vs. AAWR-Flow", vec_ms_all["cfpi_noprobe_noguide"], vec_ms_all["aawr_flow"]),
        ("Train-Time Policy Improv. (MS 2,016)", "CFPI-NoProbe vs. Aux-SameRes (Std 1,440)", vec_ms_std["cfpi_noprobe"], vec_ms_std["aux_sameres_m1"]),
        ("Train-Time Policy Improv. (MS 2,016)", "CFPI-Distill vs. Aux-SameRes (Std 1,440)", vec_ms_std["cfpi_distill"], vec_ms_std["aux_sameres_m1"]),
        ("Clock Deconfounding (RoboTwin)", "CFPI-JEPA vs. Aux-SameRes (All 400)", vec_rt_400["cfpi_adapt"], vec_rt_400["aux_sameres_m1"]),
        ("Clock Deconfounding (RoboTwin)", "CFPI-Distill vs. Aux-SameRes (OOD 243)", vec_rt_c243["cfpi_distill"], vec_rt_c243["aux_sameres_m1"]),
        ("Clock Deconfounding (RoboTwin)", "CFPI+RecBr† (tcd=0) vs. Aux-SameRes (Suite D)", vec_rt_d71_abl["cfpi_adapt_noguide"], vec_rt_d71_abl["aux_sameres_m1"]),
        ("Information & OOD Boundaries", "Passive-Belief† vs. Active CFPI (MS 2,016)", vec_ms_all["cfpi_passive_belief"], vec_ms_all["cfpi_adapt"]),
        ("Information & OOD Boundaries", "Test-Time Grad ON vs. OFF† (Confirm48)", vec_ms_c48["cfpi_adapt"], vec_ms_c48["cfpi_adapt_noguide"]),
        ("Information & OOD Boundaries", "CFPI-JEPA vs. TCD-CI (RT All 400)", vec_rt_400["cfpi_adapt"], vec_rt_400["tcd_ci_adapt"]),
    ]
    forest_rows = []
    for grp, lbl, va, vb in forest_specs:
        st = paired_diff_ci95(np.asarray(va), np.asarray(vb))
        st["group"] = grp
        st["label"] = lbl
        forest_rows.append(st)

    # Fine-Grained 14-Row Benchmark x 9-Method Success Rate Matrix (for Heatmap & 10-Spoke Radar)
    hm_methods = [
        ("aux_m1", "Future-Aux"),
        ("aux_sameres_m1", "Aux-SameRes"),
        ("dynaguide_m1", "DynaGuide"),
        ("fwm_m1", "FWM"),
        ("bcp_adapt", "BCP-Adapt"),
        ("tcd_key", "TCD-JEPA / CI"),
        ("aawr_flow", "AAWR-Flow"),
        ("cfpi_noprobe", "CFPI-NoProbe"),
        ("cfpi_distill", "CFPI-Distill"),
        ("cfpi_adapt", "CFPI-JEPA"),
    ]

    def get_ms_sub(pred_fn):
        sub = [d for nm, d in ms_files if pred_fn(nm)]
        ag, _ = aggregate_ms_group(sub, [m if m != "tcd_key" else "tcd_adapt" for m, _ in hm_methods])
        return [ag[m if m != "tcd_key" else "tcd_adapt"]["rate_pct"] for m, _ in hm_methods]

    def get_rt_sub(pred_fn):
        sub = [d for nm, d in rt_files if pred_fn(nm)]
        ag, _ = aggregate_rt_group(sub, [m if m != "tcd_key" else "tcd_ci_adapt" for m, _ in hm_methods])
        return [ag[m if m != "tcd_key" else "tcd_ci_adapt"]["rate_pct"] for m, _ in hm_methods]

    hm_rows_spec = [
        ("MS StackCube Std (720)", get_ms_sub(lambda s: "stack" in s and any(k in s for k in ("dev48_", "indep48_", "res48_")))),
        ("MS PickCube Std (720)", get_ms_sub(lambda s: "pick" in s and any(k in s for k in ("dev48_", "indep48_", "res48_")))),
        ("MS HeldOut All (864)", get_ms_sub(lambda s: any(k in s for k in ("indep48_", "res48_")))),
        ("MS HeavySlip 2.0x (144)", get_ms_sub(lambda s: "physood48_stack" in s)),
        ("MS LightSlip 0.5x (144)", get_ms_sub(lambda s: "physood48_pick" in s)),
        ("MS UltraHeavy 2.25x (144)", get_ms_sub(lambda s: "confirm48_stack" in s)),
        ("MS FeatherSlip 0.45x (144)", get_ms_sub(lambda s: "confirm48_pick" in s)),
        ("RT Suite A+B Nominal (95)", get_rt_sub(lambda s: s.startswith(("suiteA_", "suiteB_")))),
        ("RT Suite C High-Pert. (71)", get_rt_sub(lambda s: s.startswith("suiteC_"))),
        ("RT Suite D Drop-Rec. (71)", get_rt_sub(lambda s: s.startswith("suiteD_"))),
        ("RT Pre-Rend. Drop f=.45 (19)", get_rt_sub(lambda s: s == "suiteD_handover_dev_f45")),
        ("RT Suite E OOD Slip (92)", get_rt_sub(lambda s: s.startswith("suiteE_"))),
        ("RT Suite F Ind. OOD (71)", get_rt_sub(lambda s: s.startswith("suiteF_"))),
        ("RT Suite G t=0 Reserve (80)", get_rt_sub(lambda s: s.startswith("suiteG_"))),
    ]
    hm_row_labels = [r[0] for r in hm_rows_spec]
    hm_col_labels = [c[1] for c in hm_methods]
    hm_matrix = np.array([r[1] for r in hm_rows_spec], dtype=np.float32)  # [14, 10]

    # 2D Physical (mass_scale, friction_mu) OOD performance points on ManiSkill3 across key methods
    # Regimes: (0.45x, 0.15) [Confirm Pick], (0.50x, 0.16) [PhysOOD Pick], (1.0x, 0.85) [Standard 1,440],
    #          (2.00x, 0.16) [PhysOOD Stack], (2.25x, 0.15) [Confirm Stack]
    ood_2d_methods = ["aux_m1", "aux_sameres_m1", "aawr_flow", "cfpi_noprobe", "cfpi_adapt", "cfpi_adapt_noguide", "cfpi_uncapped_voi", "cfpi_distill"]
    ood_2d_regimes = []
    for r_lbl, m_val, mu_val, fn_pred in [
        ("Feather 0.45x\n(mu=0.15)", 0.45, 0.15, lambda s: "confirm48_pick" in s),
        ("Light 0.50x\n(mu=0.16)", 0.50, 0.16, lambda s: "physood48_pick" in s),
        ("Nominal 1.0x\n(mu=0.85)", 1.00, 0.85, lambda s: any(k in s for k in ("dev48_", "indep48_", "res48_"))),
        ("Heavy 2.00x\n(mu=0.16)", 2.00, 0.16, lambda s: "physood48_stack" in s),
        ("UltraHeavy 2.25x\n(mu=0.15)", 2.25, 0.15, lambda s: "confirm48_stack" in s),
    ]:
        ag_r, _ = aggregate_ms_group([d for nm, d in abl_ms_files if fn_pred(nm)], ood_2d_methods)
        ood_2d_regimes.append({
            "label": r_lbl,
            "mass": m_val,
            "mu": mu_val,
            "rates": {mk: ag_r[mk]["rate_pct"] for mk in ood_2d_methods},
        })

    # Compute real Horizon & Probe Mode Selection distribution across 4 task/phase regimes on frozen models
    # Evaluate `sample_cfpi` (`CFPI-Distill` / `CFPI-JEPA`) across real MS & RT branch states stratified by regime
    k_sel_ms, p_sel_ms = [], []
    for s_i in range(0, N_ms, 64):
        e_i = min(s_i + 64, N_ms)
        obs_s = (br_ms["pc0"][s_i:e_i].float().to(device), br_ms["st0"][s_i:e_i].float().to(device))
        _, inf_s = m_ms_dst.sample_cfpi(
            obs_s, br_ms["task_id"][s_i:e_i].to(device), torch.full((e_i - s_i,), 0.50, device=device),
            steps=12, adaptive_horizon=True, allow_probe=True, distilled=True,
            generator=torch.Generator(device=device).manual_seed(777 + s_i),
        )
        k_sel_ms.append(inf_s["k_star"].cpu().numpy())
        p_sel_ms.append(inf_s["probe_star"].cpu().numpy())
    k_sel_ms = np.concatenate(k_sel_ms)
    p_sel_ms = np.concatenate(p_sel_ms)

    k_sel_rt, p_sel_rt = [], []
    for s_i in range(0, N_rt, 32):
        e_i = min(s_i + 32, N_rt)
        obs_r = tuple(br_rt[k][s_i:e_i].float().to(device) for k in ("pc0", "dg0", "dc0", "st0"))
        _, inf_r = m_rt.sample_cfpi(
            obs_r, br_rt["task_id"][s_i:e_i].to(device), torch.full((e_i - s_i,), 0.50, device=device),
            steps=16, adaptive_horizon=True, allow_probe=True, tcd_scale=0.0,
            generator=torch.Generator(device=device).manual_seed(888 + s_i),
        )
        k_sel_rt.append(inf_r["k_star"].cpu().numpy())
        p_sel_rt.append(inf_r["probe_star"].cpu().numpy())
    k_sel_rt = np.concatenate(k_sel_rt)
    p_sel_rt = np.concatenate(p_sel_rt)

    # Save all arrays and metadata cleanly
    np.savez_compressed(
        OUT_DIR / "rich_visual_data.npz",
        # Latent geometry
        u_out_ms=u_out_ms, u_info_ms=u_info_ms,
        u_out_rt=u_out_rt, u_info_rt=u_info_rt,
        corr64_ms=corr64_ms, corr64_rt=corr64_rt,
        u_out_pca_ms=u_out_pca_ms, u_out_var_ms=u_out_var_ms,
        u_info_pca_ms=u_info_pca_ms, u_info_var_ms=u_info_var_ms,
        ms_succ6=br_ms["succ6"].float().numpy(),
        ms_yval6=br_ms["y_val6"].float().numpy(),
        ms_phys_params=pp_ms,
        ms_task_id=br_ms["task_id"].numpy(),
        ms_regret_gt=br_ms["regret_psi"].float().numpy(),
        ms_align_gt=br_ms["align_cost"].float().numpy(),
        ms_regret_pred=np.concatenate(reg_pred_ms),
        ms_align_pred=np.concatenate(aln_pred_ms),
        ms_dv_probe_pred=np.concatenate(dv_prb_ms),
        ms_q_lcb=np.concatenate(q_lcb_ms),
        rt_succ6=br_rt["succ6"].float().numpy(),
        rt_yval6=br_rt["y_val6"].float().numpy(),
        rt_phys_params=pp_rt,
        rt_task_id=br_rt["task_id"].numpy(),
        rt_clocks=br_rt["st0"][:, -1, 44].float().numpy(),
        rt_regret_gt=br_rt["regret_psi"].float().numpy(),
        rt_align_gt=br_rt["align_cost"].float().numpy(),
        rt_regret_pred=np.concatenate(reg_pred_rt),
        rt_align_pred=np.concatenate(aln_pred_rt),
        rt_dv_probe_pred=np.concatenate(dv_prb_rt),
        # Physical parity
        gt_ms=gt_ms,
        est_pre_ms=np.concatenate(est_pre_ms),
        est_pas_ms=np.concatenate(est_pas_ms),
        est_act_ms=np.concatenate(est_act_ms),
        sig_pre_ms=np.concatenate(sig_pre_ms),
        sig_pas_ms=np.concatenate(sig_pas_ms),
        sig_act_ms=np.concatenate(sig_act_ms),
        gt_rt=gt_rt,
        est_pre_rt=np.concatenate(est_pre_rt),
        est_pas_rt=np.concatenate(est_pas_rt),
        est_act_rt=np.concatenate(est_act_rt),
        # On-policy bifurcation & ODE flow dynamics
        q_fail_all=q_fail_all, q_rec_all=q_rec_all,
        u_dist_all=u_dist_all, gamma_all=gamma_all,
        GX=GX, GY=GY,
        v_base_u=v_base_u, v_base_v=v_base_v,
        v_cfpi_u=v_cfpi_u, v_cfpi_v=v_cfpi_v,
        dv_res_u=dv_res_u, dv_res_v=dv_res_v,
        v_sr_u=v_sr_u, v_sr_v=v_sr_v,
        half_span=np.array([half_span], dtype=np.float32),
        traj2d_base=traj2d_base, traj2d_sr=traj2d_sr,
        traj2d_aawr=traj2d_aawr, traj2d_cfpi=traj2d_cfpi,
        taus=taus.cpu().numpy(),
        taus_full=taus_full.cpu().numpy(),
        err_base=err_curves["base"],
        err_sameres=err_curves["sameres"],
        err_aawr=err_curves["aawr"],
        err_cfpi_tcd0=err_curves["cfpi_tcd0"],
        err_cfpi_distill=err_curves["cfpi_distill"],
        dv_stage2=np.stack(dv_curves["stage2_adapter"], axis=1),
        dv_distill=np.stack(dv_curves["midpoint_distill"], axis=1),
        dv_riem_win=np.array(dv_curves["riem_window"], dtype=np.float32),
        # 3D workspace & trajectories
        ms_pc_3d=ms_pc_3d, ms_tcp0=ms_tcp0, ms_goal=ms_goal,
        ms_tcp_fail=ms_tcp_fail, ms_tcp_rec_gt=ms_tcp_rec_gt,
        ms_tcp_cfpi=ms_tcp_cfpi, ms_tcp_aawr=ms_tcp_aawr, ms_tcp_sr=ms_tcp_sr,
        rt_pc_3d=rt_pc_3d, tipL0=tipL0, tipR0=tipR0,
        rt_tipL_sr=rt_tipL_sr, rt_tipL_rec=rt_tipL_rec,
        rt_tipL_nom=rt_tipL_nom, rt_tipR_rec=rt_tipR_rec,
        # Heatmap & mode selection
        hm_matrix=hm_matrix,
        k_sel_ms=k_sel_ms, p_sel_ms=p_sel_ms,
        k_sel_rt=k_sel_rt, p_sel_rt=p_sel_rt,
    )

    meta = {
        "hero_ms_idx": hero_idx,
        "hero_rt_idx": rt_hero_idx,
        "hm_row_labels": hm_row_labels,
        "hm_col_labels": hm_col_labels,
        "forest_rows": forest_rows,
        "ood_2d_regimes": ood_2d_regimes,
    }
    (OUT_DIR / "rich_visual_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Extract] Successfully wrote rich_visual_data.npz & rich_visual_meta.json -> {OUT_DIR}")


if __name__ == "__main__":
    main()
