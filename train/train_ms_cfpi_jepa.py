"""Unified 2-Task ManiSkill3 Trainer (`StackCube` + `PickCube`) for `CFPI-JEPA`, `CFPI-Distill`,
and Matched-Resource Strong Baselines (`Aux-SameRes` & `AAWR-Flow`).

Trains on the exact same `fit`-split dataset (`robot_phase4` + `data_stack_rft_v2` + `data_pick_rft_v2` +
`data_ms_cfpi/fit_ms_cfpi_onpolicy.pt` & `fit_ms_cfpi_branches.pt`, strictly `fit` seeds `< 6200080` / `< 6100080`):
  - `--mode cfpi`        : Full `CFPI-JEPA` + `CFPI-Distill` (UnifiedCausalBeliefFilter + Regret-VoI +
                           JEPA Quotient-Advantage Flow + On-Policy Counterfactual Bridge + Differentiable JEPA PG).
  - `--mode aawr`        : Matched-Resource `AAWR-Flow` (Asymmetric Privileged-Critic Advantage-Weighted Flow RL).
  - `--mode aux_sameres` : Matched-Resource `Future-Aux` retrained on the exact same expanded `fit` data.
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
import copy
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cfpi_jepa import CFPIJEPAManiSkillPolicy, orth_covariance_loss
from dataset_ms import load_phase4_ms, load_rft_dir
from oc_cjad_v5 import vicreg_loss
from train_ms_cd_jepa import HORIZON_MS_CD, ManiSkillCDDataset, _ms_loss, update_ema
from train_oc_cjad_v2 import compute_norm_stats


class PrivilegedAdvantageCriticMS(nn.Module):
    """Training-Only Asymmetric Privileged Critic `(V_priv, Q_priv)` for ManiSkill3 `AAWR-Flow`."""

    def __init__(self, dim: int = 320, phys_dim: int = 12, action_dim: int = 4, horizon: int = 12):
        super().__init__()
        self.v_net = nn.Sequential(
            nn.Linear(dim + phys_dim + 2, 192), nn.LayerNorm(192), nn.SiLU(),
            nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 1),
        )
        self.q_net = nn.Sequential(
            nn.Linear(dim + phys_dim + 2 + horizon * action_dim, 192), nn.LayerNorm(192), nn.SiLU(),
            nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 1),
        )

    def forward_v(self, z_pol: torch.Tensor, phys_n: torch.Tensor, phys_params: torch.Tensor) -> torch.Tensor:
        p_in = torch.stack([torch.log(phys_params[:, 0].clamp(min=0.2)), phys_params[:, 1] - 0.70], dim=-1)
        return self.v_net(torch.cat([z_pol.mean(1).detach(), phys_n, p_in], dim=-1)).squeeze(-1)

    def forward_q(self, z_pol: torch.Tensor, phys_n: torch.Tensor, phys_params: torch.Tensor,
                  act: torch.Tensor) -> torch.Tensor:
        B = act.shape[0]
        p_in = torch.stack([torch.log(phys_params[:, 0].clamp(min=0.2)), phys_params[:, 1] - 0.70], dim=-1)
        return self.q_net(torch.cat([z_pol.mean(1).detach(), phys_n, p_in, act.reshape(B, -1)], dim=-1)).squeeze(-1)


class PoolTensorMS:
    def __init__(self, pt_path: Path, device=None):
        raw = torch.load(pt_path, map_location='cpu', weights_only=False)
        self.N = int(raw['task_id'].shape[0])
        self.on_gpu = (device is not None and getattr(device, 'type', '') == 'cuda')
        self.data = {}
        for k, v in raw.items():
            t = v.float() if v.dtype == torch.float16 else v
            self.data[k] = t.to(device, non_blocking=True) if self.on_gpu else t

    def sample(self, batch_size: int, rng, device, augment: bool = False) -> dict:
        idx_np = rng.integers(0, self.N, size=batch_size)
        if self.on_gpu:
            idx = torch.as_tensor(idx_np, dtype=torch.long, device=device)
            out = {k: v.index_select(0, idx).clone() for k, v in self.data.items()}
        else:
            idx = torch.as_tensor(idx_np, dtype=torch.long)
            out = {k: v[idx].clone().to(device, non_blocking=True) for k, v in self.data.items()}
        if augment:
            out['pc0'][..., :3].add_(torch.randn_like(out['pc0'][..., :3]) * 0.002)
            out['st0'][..., :9].add_(torch.randn_like(out['st0'][..., :9]) * 0.006)
        return out


def ms_cfpi_stage1_step(model: CFPIJEPAManiSkillPolicy, ds: ManiSkillCDDataset,
                        br_pool: PoolTensorMS, rng, device, batch_size: int):
    b = ds.sample_wm(batch_size, rng, device)
    B = b['pc0'].shape[0]
    z_wm = model.encoder(b['pc0'], b['st0'], b['task_id'])
    cur_r = model.current_fut_repr(z_wm)
    mu_psi, sigma_psi, prec_t, carry_0 = model.belief_filter(b['pc0'], b['st0'])
    f_jepa, f_phys, u_out, u_info = model.world.predict(
        z_wm, cur_r, mu_psi, sigma_psi, b['act'], b['task_id'], b['dt_stride']
    )
    p_cur = model.norm_phys(b['phys_cur'])
    p_fut = model.norm_phys(b['phys_fut'])

    f_targ, z_fut_list = model.encode_target_horizons(b['pc_f'], b['st_f'], b['task_id'], return_zh=True)
    with torch.no_grad():
        z_clean = model.target_encoder(b['pc0_clean'], b['st0_clean'], b['task_id'])
    l_inv = (1.0 - F.cosine_similarity(z_wm, z_clean, dim=-1)).mean()

    S = model.num_slots
    mu_1, sig_1, _, _ = model.belief_filter(
        b['pc_f'][0], b['st_f'][0], belief_carry=carry_0,
        f_cur=f_targ[:, :S].detach(), f_pred_prev=f_jepa[:, :S].detach(),
        prev_cmd=b['act'][:, :2].mean(dim=1).detach(),
    )
    native_pp = torch.tensor([1.0, 0.85], device=device).unsqueeze(0).expand(B, -1)
    l_phys_native = 0.5 * (
        model.belief_filter.physics_grounding_loss(mu_psi, sigma_psi, native_pp)
        + model.belief_filter.physics_grounding_loss(mu_1, sig_1, native_pp)
    )
    u_targ = model.world.extract_u_out(f_targ, mu_psi.detach(), sigma_psi.detach(), b['task_id']).detach()
    u_post = model.world.extract_u_out(f_jepa.detach(), mu_1, sig_1, b['task_id'])
    l_orth = orth_covariance_loss(u_out, u_info)

    l_dyn = (
        1.5 * F.smooth_l1_loss(f_jepa, f_targ)
        + 0.7 * F.smooth_l1_loss(u_out, u_targ)
        + 0.35 * F.smooth_l1_loss(u_post, u_targ)
        + 0.6 * F.smooth_l1_loss(f_phys, p_fut)
        + 0.5 * F.smooth_l1_loss(model.cur_phys_head(z_wm.mean(1)), p_cur)
        + 0.30 * l_inv + 0.16 * l_phys_native + 0.45 * l_orth + 0.05 * vicreg_loss(z_wm)
    )

    win_m = b['labels'][:, 0] > 0.5
    u_star, v_logit = model.world.optimal_anchor(z_wm.detach(), mu_psi.detach(), sigma_psi.detach(), b['task_id'], b['dt_stride'])
    l_dec = 0.5 * F.binary_cross_entropy_with_logits(v_logit, b['labels'][:, 0])
    if win_m.any():
        l_dec = l_dec + F.smooth_l1_loss(u_star[win_m], u_targ[win_m])

    cf_bs = max(batch_size // 2, 16)
    if len(ds.cf_equiv) >= 8:
        e1, e2 = ds.sample_pairs(ds.cf_equiv, cf_bs // 2, rng, device)
        ze = model.encoder(e1['pc0'], e1['st0'], e1['task_id'])
        ce = model.current_fut_repr(ze)
        me, se, _, _ = model.belief_filter(e1['pc0'], e1['st0'])
        _, _, uo1, _ = model.world.predict(ze, ce, me, se, e1['act'], e1['task_id'], e1['dt_stride'])
        _, _, uo2, _ = model.world.predict(ze, ce, me, se, e2['act'], e2['task_id'], e2['dt_stride'])
        l_dec = l_dec + 0.8 * F.smooth_l1_loss(uo1, uo2)

    l_rank = torch.tensor(0.0, device=device)
    if len(ds.cf_bifurc) >= 8:
        w1, l2 = ds.sample_pairs(ds.cf_bifurc, cf_bs, rng, device)
        zw = model.encoder(w1['pc0'], w1['st0'], w1['task_id'])
        cw = model.current_fut_repr(zw)
        mw, sw_b, _, _ = model.belief_filter(w1['pc0'], w1['st0'])
        fw, _, uw, ui_w = model.world.predict(zw, cw, mw, sw_b, w1['act'], w1['task_id'], w1['dt_stride'])
        fl, _, ul, ui_l = model.world.predict(zw, cw, mw, sw_b, l2['act'], l2['task_id'], l2['dt_stride'])
        tw = model.encode_target_horizons(w1['pc_f'], w1['st_f'], w1['task_id'])
        tl = model.encode_target_horizons(l2['pc_f'], l2['st_f'], l2['task_id'])
        l_dec = l_dec + F.smooth_l1_loss(fw - fl, tw - tl)
        u_dist = (uw - ul).norm(dim=-1).mean(dim=-1)
        u_st_cf, _ = model.world.optimal_anchor(zw.detach(), mw.detach(), sw_b.detach(), w1['task_id'], w1['dt_stride'])
        d_pos = (1.0 - F.cosine_similarity(u_st_cf, uw.detach(), dim=-1)).mean(dim=-1)
        d_neg = (1.0 - F.cosine_similarity(u_st_cf, ul.detach(), dim=-1)).mean(dim=-1)
        l_dec = l_dec + 0.7 * F.relu(1.10 - u_dist).mean() + 0.6 * F.relu(0.22 + d_pos - d_neg).mean()

        dq_w = model.world.evaluate_decision_quantities(zw.detach(), mw.detach(), sw_b.detach(), fw, cw.detach(), uw, ui_w, w1['task_id'])
        dq_l = model.world.evaluate_decision_quantities(zw.detach(), mw.detach(), sw_b.detach(), fl, cw.detach(), ul, ui_l, w1['task_id'])
        l_rank = F.softplus(1.0 - 3.2 * (dq_w['q_ens'][..., :3].mean((1, 2)) - dq_l['q_ens'][..., :3].mean((1, 2)))).mean()

    with torch.no_grad():
        v_futs, fut_dp = [], []
        for hi in range(4):
            zh_t = z_fut_list[hi]
            mh, sh, pfh, _ = model.belief_filter(b['pc_f'][hi], b['st_f'][hi])
            fut_dp.append((pfh - prec_t).clamp(0.0, 4.0))
            if hi < 3:
                _, vl_h = model.world.optimal_anchor(zh_t, mh, sh, b['task_id'], b['dt_stride'])
                v_futs.append(torch.sigmoid(vl_h))
        y_td = (0.65 * b['labels'][:, 0:1].expand(-1, 3) + 0.35 * torch.stack(v_futs, dim=-1)).clamp(0.0, 1.0)
        targ_dp = torch.stack(fut_dp, dim=1)
        d_obj_goal_g = (b['phys_cur'][:, 0:3] - b['st0'][:, -1, 25:28]).norm(dim=-1)
        near_stack_g = (b['task_id'] == 0) & (d_obj_goal_g < 0.068)
        aln_targ_g = torch.where(near_stack_g, torch.full_like(d_obj_goal_g, 0.32),
                                 torch.where(d_obj_goal_g < 0.095, torch.full_like(d_obj_goal_g, 0.14), torch.full_like(d_obj_goal_g, 0.03)))

    dq_gen = model.world.evaluate_decision_quantities(
        z_wm.detach(), mu_psi.detach(), sigma_psi.detach(), f_jepa.detach(), cur_r.detach(),
        u_out.detach(), u_info.detach(), b['task_id'],
    )
    E = dq_gen['q_ens'].shape[1]
    l_td = (
        F.binary_cross_entropy_with_logits(dq_gen['q_ens'][..., :3], y_td.unsqueeze(1).expand(-1, E, -1))
        + 0.25 * F.smooth_l1_loss(dq_gen['delta_prec'], targ_dp)
        + 0.45 * F.smooth_l1_loss(dq_gen['align_cost'], aln_targ_g)
    )

    # --- Part B: 6-Branch Regret-Labeled Counterfactual Supervision (`fit_ms_cfpi_branches.pt`) ---
    br = br_pool.sample(batch_size, rng, device, augment=True)
    Bb = br['pc0'].shape[0]
    dt_b = torch.full((Bb,), 0.50, device=device)
    zb = model.encoder(br['pc0'], br['st0'], br['task_id'])
    cb = model.current_fut_repr(zb)
    mb, sb, _, carry_b = model.belief_filter(br['pc0'], br['st0'])
    use_pre0 = (torch.rand((Bb, 1), device=device) < 0.50).to(mb.dtype)
    mb_w = (1.0 - use_pre0) * mb
    sb_w = use_pre0 * torch.ones_like(sb) + (1.0 - use_pre0) * sb

    f_nom, p_nom, uo_nom, ui_nom = model.world.predict(zb, cb, mb_w, sb_w, br['a_nom'], br['task_id'], dt_b)
    f_prb, p_prb, uo_prb, ui_prb = model.world.predict(zb, cb, mb_w, sb_w, br['a_probe'], br['task_id'], dt_b)
    f_opt, _, uo_opt, ui_opt = model.world.predict(zb, cb, mb_w, sb_w, br['a_win_opt'], br['task_id'], dt_b)

    t_f2_nom, _ = model.encode_single_target(br['pc_f2_nom'], br['st_f2_nom'], br['task_id'])
    t_f2_prb, _ = model.encode_single_target(br['pc_f2_prb'], br['st_f2_prb'], br['task_id'])
    mb_n2, sb_n2, _, _ = model.belief_filter(
        br['pc_f2_nom'], br['st_f2_nom'], belief_carry=carry_b,
        f_cur=t_f2_nom.detach(), f_pred_prev=f_nom[:, :S].detach(), prev_cmd=br['a_nom'][:, :2].mean(1).detach(),
    )
    mb_p2, sb_p2, _, _ = model.belief_filter(
        br['pc_f2_prb'], br['st_f2_prb'], belief_carry=carry_b,
        f_cur=t_f2_prb.detach(), f_pred_prev=f_prb[:, :S].detach(), prev_cmd=br['a_probe'][:, :2].mean(1).detach(),
    )
    l_phys_br = (
        0.25 * model.belief_filter.physics_grounding_loss(mb, sb, br['phys_params'])
        + 0.30 * model.belief_filter.physics_grounding_loss(mb_n2, sb_n2, br['phys_params'])
        + 0.70 * model.belief_filter.physics_grounding_loss(mb_p2, sb_p2, br['phys_params'])
    )
    l_br_dyn = (
        F.smooth_l1_loss(f_nom[:, :S], t_f2_nom) + F.smooth_l1_loss(f_prb[:, :S], t_f2_prb)
        + 0.5 * F.smooth_l1_loss(p_nom[:, 0], model.norm_phys(br['phys_f2_nom']))
        + 0.5 * F.smooth_l1_loss(p_prb[:, 0], model.norm_phys(br['phys_f2_prb']))
        + 0.4 * orth_covariance_loss(uo_prb, ui_prb)
    )

    yv = br['y_val6']
    y_op4, y_op3, y_res2, y_reo2, y_pmk2, y_prl2 = yv[:, 0], yv[:, 1], yv[:, 2], yv[:, 3], yv[:, 4], yv[:, 5]
    y_q_nom = torch.stack([y_reo2, y_op3, y_op4], dim=-1)
    targ_resamp = (y_res2 - y_op4).clamp(-0.45, 0.45)
    targ_obs = (y_reo2 - y_res2).clamp(-0.45, 0.45)
    targ_mech = (y_pmk2 - y_reo2).clamp(-0.35, 0.40)
    targ_cinfo = (y_prl2 - y_pmk2).clamp(-0.35, 0.40)
    low_mu_f = (br['phys_params'][:, 1] < 0.45).float()
    targ_sw = (F.relu(y_op4 - y_reo2) + 1.2 * F.relu(br['slip_k2'] - br['slip_k4']) + 0.10 * low_mu_f * br['qdot_jump']).clamp(0.0, 0.45)

    dq_nom = model.world.evaluate_decision_quantities(zb.detach(), mb_w.detach(), sb_w.detach(), f_nom, cb.detach(), uo_nom, ui_nom, br['task_id'])
    dq_prb = model.world.evaluate_decision_quantities(zb.detach(), mb_w.detach(), sb_w.detach(), f_prb, cb.detach(), uo_prb, ui_prb, br['task_id'])
    dq_opt = model.world.evaluate_decision_quantities(zb.detach(), mb_w.detach(), sb_w.detach(), f_opt, cb.detach(), uo_opt, ui_opt, br['task_id'])

    l_q_br = (
        F.binary_cross_entropy_with_logits(dq_nom['q_ens'][..., :3], y_q_nom.unsqueeze(1).expand(-1, E, -1))
        + 0.6 * F.binary_cross_entropy_with_logits(dq_prb['q_ens'][..., 0], y_prl2.unsqueeze(1).expand(-1, E))
        + 0.5 * F.binary_cross_entropy_with_logits(dq_opt['q_ens'][..., 2], yv.max(-1).values.clamp(min=0.88).unsqueeze(1).expand(-1, E))
    )
    l_payoff = (
        F.smooth_l1_loss(dq_nom['dv_resamp'], targ_resamp)
        + F.smooth_l1_loss(dq_nom['dv_obs'], targ_obs)
        + F.smooth_l1_loss(dq_nom['r_switch'], targ_sw)
        + F.smooth_l1_loss(dq_prb['dv_mech'], targ_mech)
        + 1.35 * F.smooth_l1_loss(dq_prb['dv_causal_info'], targ_cinfo)
        + 1.10 * F.smooth_l1_loss(dq_prb['regret_psi'], br['regret_psi'])
        + 1.10 * F.smooth_l1_loss(dq_nom['align_cost'], br['align_cost'])
        + 0.35 * F.smooth_l1_loss(dq_prb['probe_slip_pred'], br['probe_slip_obs'])
    )
    info_better = targ_cinfo > 0.015
    if info_better.any():
        l_payoff = l_payoff + 0.45 * F.relu(0.03 - (dq_prb['dv_causal_info'][info_better] - dq_nom['dv_causal_info'][info_better])).mean()

    u_st_b, vl_b = model.world.optimal_anchor(zb.detach(), mb.detach(), sb.detach(), br['task_id'], dt_b)
    l_br_star = 0.5 * F.binary_cross_entropy_with_logits(vl_b, yv.max(-1).values) + 0.5 * F.smooth_l1_loss(u_st_b, uo_opt.detach())

    total = l_dyn + 1.0 * l_dec + 0.6 * l_td + 0.8 * l_rank + 0.8 * l_phys_br + 0.8 * l_br_dyn + 1.2 * l_q_br + 1.5 * l_payoff + l_br_star
    return total, {
        'dyn': round(l_dyn.item(), 4), 'orth': round(l_orth.item(), 5),
        'q_br': round(l_q_br.item(), 4), 'pay': round(l_payoff.item(), 4), 'p_bel': round(l_phys_br.item(), 4),
    }


def calibrate_ms_cfpi_heads(model: CFPIJEPAManiSkillPolicy, br_pool: PoolTensorMS, device, steps: int = 750):
    model.eval()
    head_p = []
    for m in (model.world.horizon_payoff_head, model.world.probe_voi_head, model.world.regret_head, model.world.align_cost_head):
        for p in m.parameters():
            p.requires_grad_(True)
            head_p.append(p)
    opt = torch.optim.AdamW(head_p, lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(20261207)
    for _ in range(steps):
        br = br_pool.sample(min(64, br_pool.N), rng, device, augment=False)
        B = br['task_id'].shape[0]
        dt = torch.full((B,), 0.50, device=device)
        with torch.no_grad():
            zw = model.wm_encoder(br['pc0'], br['st0'], br['task_id'])
            cr = model.current_fut_repr(zw)
            mp_post, sp_post, _, _ = model.belief_filter(br['pc0'], br['st0'])
            use_post = (torch.rand((B, 1), device=device) < 0.35).to(mp_post.dtype)
            mp = use_post * mp_post
            sp = (1.0 - use_post) * torch.ones_like(sp_post) + use_post * sp_post
            mp0 = torch.zeros_like(mp_post)
            sp0 = torch.ones_like(sp_post)
            fn, _, uon, uin = model.world.predict(zw, cr, mp, sp, br['a_nom'], br['task_id'], dt)
            fp, _, uop, uip = model.world.predict(zw, cr, mp0, sp0, br['a_probe'], br['task_id'], dt)
        yv = br['y_val6']
        y_op4, _, y_res2, y_reo2, y_pmk2, y_prl2 = yv[:, 0], yv[:, 1], yv[:, 2], yv[:, 3], yv[:, 4], yv[:, 5]
        low_mu = (br['phys_params'][:, 1] < 0.45).float()
        targ_sw = (F.relu(y_op4 - y_reo2) + 1.2 * F.relu(br['slip_k2'] - br['slip_k4']) + 0.10 * low_mu * br['qdot_jump']).clamp(0.0, 0.45)
        dqn = model.world.evaluate_decision_quantities(zw, mp, sp, fn, cr, uon, uin, br['task_id'])
        dqp = model.world.evaluate_decision_quantities(zw, mp0, sp0, fp, cr, uop, uip, br['task_id'])
        loss = (
            F.smooth_l1_loss(dqn['dv_resamp'], (y_res2 - y_op4).clamp(-0.45, 0.45))
            + F.smooth_l1_loss(dqn['dv_obs'], (y_reo2 - y_res2).clamp(-0.45, 0.45))
            + F.smooth_l1_loss(dqn['r_switch'], targ_sw)
            + F.smooth_l1_loss(dqp['dv_mech'], (y_pmk2 - y_reo2).clamp(-0.35, 0.40))
            + 1.35 * F.smooth_l1_loss(dqp['dv_causal_info'], (y_prl2 - y_pmk2).clamp(-0.35, 0.40))
            + 1.20 * F.smooth_l1_loss(dqp['regret_psi'], br['regret_psi'])
            + 1.20 * F.smooth_l1_loss(dqn['align_cost'], br['align_cost'])
        )
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    for p in head_p:
        p.requires_grad_(False)


def ms_cfpi_stage2_step(model: CFPIJEPAManiSkillPolicy, ref_dit: nn.Module, ds: ManiSkillCDDataset,
                        br_pool: PoolTensorMS, onp_pool: PoolTensorMS, rng, device, batch_size: int):
    model.encoder.eval(); model.wm_encoder.eval(); model.world.eval(); model.belief_filter.eval()
    arm_mask = model.arm_mask.to(device)
    S = model.num_slots

    b = ds.sample_policy(batch_size, rng, device, augment=True, include_cf_bridge=True)
    Bb = max(batch_size // 4, 16)
    br = br_pool.sample(Bb, rng, device, augment=True)
    onp = onp_pool.sample(max(batch_size // 3, 16), rng, device, augment=True)
    B = b['act'].shape[0]
    dt_g = torch.full((B,), 0.50, device=device)
    dt_b = torch.full((Bb,), 0.50, device=device)

    with torch.no_grad():
        zp_g = model.encoder(b['pc0'], b['st0'], b['task_id'])
        zw_g = model.wm_encoder(b['pc0'], b['st0'], b['task_id'])
        cr_g = model.current_fut_repr(zw_g)
        qd_g = model._extract_qdot_prev(b['st0'])
        cc_g = model.compute_contact_cue(b['pc0'], b['st0'])
        cc_b = model.compute_contact_cue(br['pc0'], br['st0'])
        cc_p2 = model.compute_contact_cue(br['pc_f2_prb'], br['st_f2_prb'])
        mp_g = torch.zeros((B, model.belief_dim), device=device, dtype=zp_g.dtype)
        sp_g = torch.ones((B, model.belief_dim), device=device, dtype=zp_g.dtype)
        ph_g = torch.zeros((B, 2), device=device, dtype=zp_g.dtype)

        u_st_g, vl_g = model.world.optimal_anchor(zw_g.float(), mp_g.float(), sp_g.float(), b['task_id'], dt_g)
        fj_g, _, uo_g, ui_g = model.world.predict(zw_g.float(), cr_g.float(), mp_g.float(), sp_g.float(), b['act'].float(), b['task_id'], dt_g)
        dq_g = model.world.evaluate_decision_quantities(zw_g.float(), mp_g.float(), sp_g.float(), fj_g, cr_g.float(), uo_g, ui_g, b['task_id'])
        q_g = torch.sigmoid(dq_g['q_ens'][..., :3]).mean((1, 2))
        v_g = torch.sigmoid(vl_g)
        d_u = (uo_g - u_st_g).norm(dim=-1).mean(-1)
        adv_jepa = (q_g - v_g) + 0.45 * (d_u.mean() - d_u)
        w_jepa_g = torch.exp(adv_jepa / 0.38).clamp(0.50, 2.80).detach()

        zp_b = model.encoder(br['pc0'], br['st0'], br['task_id'])
        zw_b = model.wm_encoder(br['pc0'], br['st0'], br['task_id'])
        mp_b0, sp_b0, _, carry_b = model.belief_filter(br['pc0'], br['st0'])
        cr_b = model.current_fut_repr(zw_b)
        qd_b = model._extract_qdot_prev(br['st0'])
        f_prb_0, _, _, _ = model.world.predict(zw_b, cr_b, mp_b0, sp_b0, br['a_probe'], br['task_id'], dt_b)

        zp_p2 = model.encoder(br['pc_f2_prb'], br['st_f2_prb'], br['task_id'])
        zw_p2 = model.wm_encoder(br['pc_f2_prb'], br['st_f2_prb'], br['task_id'])
        cr_p2 = model.current_fut_repr(zw_p2)
        fin_p2 = cr_p2 - f_prb_0[:, :S]
        mp_p2, sp_p2, _, _ = model.belief_filter(
            br['pc_f2_prb'], br['st_f2_prb'], belief_carry=carry_b,
            f_cur=cr_p2, f_pred_prev=f_prb_0[:, :S], prev_cmd=br['a_probe'][:, :2].mean(1),
        )
        ph_p2 = model.belief_filter.phys_probe_mean(mp_p2.float()).to(zp_p2.dtype)
        is_anom_br = ((br['phys_params'][:, 1] < 0.55) | ((br['phys_params'][:, 0] - 1.0).abs() > 0.25)).float().view(Bb, 1)
        mp_p2 = is_anom_br * mp_p2
        sp_p2 = 1.0 - is_anom_br * (1.0 - sp_p2)
        ph_p2 = is_anom_br * ph_p2
        fin_p2 = fin_p2 * is_anom_br.unsqueeze(-1)
        qd_p2 = model._extract_qdot_prev(br['st_f2_prb'])

        mp_b_pre = torch.zeros_like(mp_b0)
        sp_b_pre = torch.ones_like(sp_b0)
        ph_b_pre = torch.zeros((Bb, 2), device=device, dtype=zp_b.dtype)

    yv = br['y_val6']
    y_op4, y_op3, _, y_reo2, y_pmk2, y_prl2 = yv[:, 0], yv[:, 1], yv[:, 2], yv[:, 3], yv[:, 4], yv[:, 5]
    can_prb_br = br['align_cost'] < 0.22
    use_probe = can_prb_br & ((y_prl2 > y_pmk2 + 0.015) | ((y_prl2 >= y_reo2) & (br['regret_psi'] > 0.08)))
    use_k2 = (~use_probe) & ((y_reo2 > y_op4 + 0.025) | (br['align_cost'] >= 0.22))
    use_k3 = (~use_probe) & (~use_k2) & (y_op3 > y_op4 + 0.02)
    k_br = torch.full((Bb,), 4, dtype=torch.long, device=device)
    k_br = torch.where(use_k3, torch.full_like(k_br, 3), k_br)
    k_br = torch.where(use_k2 | use_probe, torch.full_like(k_br, 2), k_br)
    p_br = use_probe.long()

    # Keep clean in-distribution horizon targets on `aux_best` manifold + physics-adapted post-probe targets!
    a_nom_sm = br['a_nom'].clone()
    a_nom_sm[:, 0:2, :3] = 0.60 * a_nom_sm[:, 0:2, :3] + 0.40 * (0.5 * (a_nom_sm[:, 0:1, :3] + a_nom_sm[:, 1:2, :3]))
    a_nom_sm[:, 2:4, :3] = 0.60 * a_nom_sm[:, 2:4, :3] + 0.40 * (0.5 * (a_nom_sm[:, 2:3, :3] + a_nom_sm[:, 3:4, :3]))
    a_commit = torch.where((k_br >= 3)[:, None, None], a_nom_sm, br['a_nom'])
    a_targ_br = torch.where(use_probe[:, None, None], br['a_probe'], a_commit)

    # On ManiSkill3 (`pd_ee_delta_pose`), each step is already an incremental TCP delta (no joint origin subtraction needed!)
    a_phys_src = torch.where((br['phys_params'][:, 1] < 0.48)[:, None, None], br['a_opt_slip'], br['a_opt_nom'])
    a_post_opt = torch.cat([a_phys_src[:, 2:], a_phys_src[:, -1:].expand(-1, 2, -1)], dim=1).clamp(-1.0, 1.0)
    k_p2 = torch.where(br['align_cost'] >= 0.22, torch.full((Bb,), 2, dtype=torch.long, device=device),
                       torch.full((Bb,), 3, dtype=torch.long, device=device))
    p_p2 = torch.zeros((Bb,), dtype=torch.long, device=device)

    k_gen = (b['dt_stride'] * 4.0).round().long().clamp(2, 4)
    p_gen = torch.zeros((B,), dtype=torch.long, device=device)

    act_all = torch.cat([b['act'], a_targ_br, a_post_opt], dim=0)
    zp_all = torch.cat([zp_g, zp_b, zp_p2], dim=0)
    mp_all = torch.cat([mp_g, mp_b_pre, mp_p2], dim=0)
    sp_all = torch.cat([sp_g, sp_b_pre, sp_p2], dim=0)
    ph_all = torch.cat([ph_g, ph_b_pre, ph_p2], dim=0)
    qd_all = torch.cat([qd_g, qd_b, qd_p2], dim=0)
    cc_all = torch.cat([cc_g, cc_b, cc_p2], dim=0)
    k_all = torch.cat([k_gen, k_br, k_p2], dim=0)
    p_all = torch.cat([p_gen, p_br, p_p2], dim=0)
    dt_all = torch.full((act_all.shape[0],), 0.50, device=device)
    fin_all = torch.cat([torch.zeros((B + Bb, S, model.fut_dim), device=device), fin_p2], dim=0)
    w_all = torch.cat([
        w_jepa_g,
        (1.10 + 1.40 * (yv.max(-1).values - yv.mean(-1)).clamp(0.0, 0.8)).detach(),
        (1.15 + 1.80 * (y_prl2 - y_pmk2).clamp(0.0, 0.6)).detach(),
    ], dim=0)

    eps = torch.randn_like(act_all)
    tau = torch.rand(act_all.shape[0], device=device)
    x_t = (1.0 - tau[:, None, None]) * act_all + tau[:, None, None] * eps
    v_pred, dv_res = model.dit.forward_vel(
        x_t, tau, zp_all, dt_all, use_cfpi=True,
        mu_psi=mp_all, sigma_psi=sp_all, phys_hat=ph_all,
        k_mode=k_all, probe_flag=p_all, qdot_prev=qd_all, f_innov=fin_all, contact_cue=cc_all, return_res=True,
    )
    with torch.no_grad():
        v_ref_g = ref_dit.forward_base(x_t[:B], tau[:B], zp_g, dt_g)
        w_clean = (q_g >= v_g - 0.04).float()
    loss_anchor = 0.72 * (w_clean * (v_pred[:B] - v_ref_g).pow(2).mean(dim=(1, 2))).mean()
    w_h = torch.linspace(1.6, 0.5, act_all.shape[1], device=device, dtype=v_pred.dtype).view(1, -1, 1)
    per_s = ((v_pred - (act_all - eps)).pow(2) * w_h).mean(dim=(1, 2))
    loss_awfm = (w_all * per_s).mean() / w_all.mean().clamp(min=0.5) + loss_anchor

    # 2. On-Policy Failure-to-Recovery Counterfactual Bridge (`fit_ms_cfpi_onpolicy.pt`)
    Nb = onp['a_fail'].shape[0]
    a_rec = onp['a_rec_opt']
    a_fail = onp['a_fail']
    dt_cb = torch.full((Nb,), 0.50, device=device)
    k_cb = torch.where(onp['align_cost'] >= 0.22, torch.full((Nb,), 2, dtype=torch.long, device=device),
                       torch.full((Nb,), 3, dtype=torch.long, device=device))
    p_cb = torch.zeros((Nb,), dtype=torch.long, device=device)
    with torch.no_grad():
        zp_cb = model.encoder(onp['pc0'], onp['st0'], onp['task_id'])
        zw_cb = model.wm_encoder(onp['pc0'], onp['st0'], onp['task_id'])
        mp_cb_r, sp_cb_r, _, _ = model.belief_filter(onp['pc0'], onp['st0'])
        is_an_cb = ((onp['phys_params'][:, 1] < 0.50) | (onp['phys_params'][:, 0] > 1.30)).float().view(Nb, 1)
        mp_cb = is_an_cb * mp_cb_r
        sp_cb = 1.0 - is_an_cb * (1.0 - sp_cb_r)
        ph_cb = is_an_cb * model.belief_filter.phys_probe_mean(mp_cb_r.float()).to(zp_cb.dtype)
        cr_cb = model.current_fut_repr(zw_cb)
        qd_cb = model._extract_qdot_prev(onp['st0'])
        cc_cb = model.compute_contact_cue(onp['pc0'], onp['st0'])
        fj_r_cb, _, uo_rec, ui_r_cb = model.world.predict(zw_cb.float(), cr_cb.float(), mp_cb.float(), sp_cb.float(), a_rec.float(), onp['task_id'], dt_cb)
        fj_f_cb, _, uo_fail, ui_f_cb = model.world.predict(zw_cb.float(), cr_cb.float(), mp_cb.float(), sp_cb.float(), a_fail.float(), onp['task_id'], dt_cb)
        dq_r_cb = model.world.evaluate_decision_quantities(zw_cb.float(), mp_cb.float(), sp_cb.float(), fj_r_cb, cr_cb.float(), uo_rec, ui_r_cb, onp['task_id'])
        dq_f_cb = model.world.evaluate_decision_quantities(zw_cb.float(), mp_cb.float(), sp_cb.float(), fj_f_cb, cr_cb.float(), uo_fail, ui_f_cb, onp['task_id'])
        adv_cb = ((torch.sigmoid(dq_r_cb['q_ens'][..., :3]).mean((1, 2)) - torch.sigmoid(dq_f_cb['q_ens'][..., :3]).mean((1, 2))) / 0.18).clamp(0.0, 1.20)
        gamma_jepa = (adv_cb * torch.tanh((uo_rec - uo_fail).norm(dim=-1).mean(-1) / 0.40)).clamp(0.0, 1.0).detach()

    tau_cb = 0.20 + 0.62 * torch.rand(Nb, device=device)
    eta_cb = 0.25 + 0.50 * torch.rand((Nb, 1, 1), device=device)
    a_corr = (1.0 - eta_cb) * a_rec + eta_cb * a_fail
    x_tilde = (1.0 - tau_cb[:, None, None]) * a_corr + tau_cb[:, None, None] * torch.randn_like(a_rec)
    v_targ_bridge = (a_rec - x_tilde) / tau_cb[:, None, None].clamp(min=0.18)
    v_bridge_pred = model.dit.forward_vel(
        x_tilde, tau_cb, zp_cb, dt_cb, use_cfpi=True,
        mu_psi=mp_cb, sigma_psi=sp_cb, phys_hat=ph_cb, k_mode=k_cb, probe_flag=p_cb, qdot_prev=qd_cb, contact_cue=cc_cb,
    )
    loss_bridge = (gamma_jepa * (v_bridge_pred - v_targ_bridge).pow(2).mean(dim=(1, 2))).mean()

    # 3. Differentiable In-Training JEPA World-Model Rollout Policy Gradient (`L_JEPA_PG`)
    Npg = min(24, B)
    tau_pg = 0.16 + 0.44 * torch.rand(Npg, device=device)
    x_pg = (1.0 - tau_pg[:, None, None]) * b['act'][:Npg] + tau_pg[:, None, None] * torch.randn_like(b['act'][:Npg])
    v_pg, dv_pg = model.dit.forward_vel(
        x_pg, tau_pg, zp_g[:Npg], dt_g[:Npg], use_cfpi=True,
        mu_psi=mp_g[:Npg], sigma_psi=sp_g[:Npg], phys_hat=ph_g[:Npg],
        k_mode=k_gen[:Npg], probe_flag=p_gen[:Npg], qdot_prev=qd_g[:Npg], contact_cue=cc_g[:Npg], return_res=True,
    )
    a0_pg_raw = x_pg + tau_pg[:, None, None] * v_pg
    a0_pg = a0_pg_raw.clamp(-1.0, 1.0) + 0.15 * (a0_pg_raw - a0_pg_raw.clamp(-1.0, 1.0))
    fj_pg, _, uo_pg, ui_pg = model.world.predict(
        zw_g[:Npg].float(), cr_g[:Npg].float(), mp_g[:Npg].float(), sp_g[:Npg].float(),
        a0_pg.float(), b['task_id'][:Npg], dt_g[:Npg],
    )
    dq_pg = model.world.evaluate_decision_quantities(
        zw_g[:Npg].float(), mp_g[:Npg].float(), sp_g[:Npg].float(),
        fj_pg, cr_g[:Npg].float(), uo_pg, ui_pg, b['task_id'][:Npg],
    )
    q_pg = torch.sigmoid(dq_pg['q_ens'][..., :3]).mean((1, 2))
    loss_jepa_pg = (
        0.65 * (uo_pg - u_st_g[:Npg].detach()).pow(2).mean()
        - 0.24 * q_pg.mean()
        + 0.12 * dv_pg.float().pow(2).mean()
    )

    # 4. Vanishing SPD Riemannian Metric + BCP
    n_cf = min(16, Nb)
    n_cl = min(8, B)
    tau_rm = 0.16 + 0.64 * torch.rand(n_cf + n_cl, device=device)
    a_rm_init = torch.cat([a_fail[:n_cf], b['act'][:n_cl]], dim=0)
    a_rm_ref = torch.cat([a_rec[:n_cf], b['act'][:n_cl]], dim=0)
    x_rm = (1.0 - tau_rm[:, None, None]) * a_rm_init + tau_rm[:, None, None] * torch.randn_like(a_rm_init)
    zp_rm = torch.cat([zp_cb[:n_cf], zp_g[:n_cl]], dim=0)
    zw_rm = torch.cat([zw_cb[:n_cf], zw_g[:n_cl]], dim=0)
    mp_rm = torch.cat([mp_cb[:n_cf], mp_g[:n_cl]], dim=0)
    sp_rm = torch.cat([sp_cb[:n_cf], sp_g[:n_cl]], dim=0)
    ph_rm = torch.cat([ph_cb[:n_cf], ph_g[:n_cl]], dim=0)
    cr_rm = torch.cat([cr_cb[:n_cf], cr_g[:n_cl]], dim=0)
    qd_rm = torch.cat([qd_cb[:n_cf], qd_g[:n_cl]], dim=0)
    cc_rm = torch.cat([cc_cb[:n_cf], cc_g[:n_cl]], dim=0)
    tid_rm = torch.cat([onp['task_id'][:n_cf], b['task_id'][:n_cl]], dim=0)
    dt_rm = torch.full((n_cf + n_cl,), 0.50, device=device)
    k_rm = torch.cat([k_cb[:n_cf], k_gen[:n_cl]], dim=0)
    p_rm = torch.zeros_like(k_rm)

    with torch.no_grad():
        vb_rm = model.dit.forward_vel(
            x_rm, tau_rm, zp_rm, dt_rm, use_cfpi=True,
            mu_psi=mp_rm, sigma_psi=sp_rm, phys_hat=ph_rm, k_mode=k_rm, probe_flag=p_rm, qdot_prev=qd_rm, contact_cue=cc_rm,
        )
    gd_rm = model.world.compute_vanishing_guidance(
        zw_rm, mp_rm, sp_rm, cr_rm, model.belief_filter, x_rm, vb_rm, tau_rm, tid_rm, dt_rm, k_rm, p_rm, qd_rm, arm_mask
    )
    dv_rm, s_dir, log_w = model.dit.apply_vanishing_riemannian(
        x_rm, gd_rm['a0'].to(x_rm.dtype), gd_rm['g_raw'].to(x_rm.dtype), gd_rm['delta_cf'].to(x_rm.dtype),
        tau_rm, zp_rm, mp_rm, sp_rm, gd_rm['fb_sum'].to(x_rm.dtype), tcd_scale=0.18,
    )
    diff_bad = a_rm_ref[:n_cf] - gd_rm['a0'][:n_cf].to(a_rm_ref.dtype)
    d_u_star = diff_bad / diff_bad.norm(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    s_u = s_dir[:n_cf] / s_dir[:n_cf].norm(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    loss_riem = (
        0.60 * (1.0 - (s_u * d_u_star).sum(dim=(1, 2)).mean())
        + F.smooth_l1_loss(dv_rm[:n_cf], diff_bad.clamp(-0.26, 0.26))
        + 0.50 * dv_rm[n_cf:].pow(2).mean() + 0.02 * log_w.pow(2).mean()
    )
    loss_bcp = model.bcp_head.bcp_loss(zp_b, br['a_nom'], y_reo2, y_op3, y_op4, query_penalty=0.032)

    total = loss_awfm + 0.40 * loss_bridge + 0.25 * loss_jepa_pg + 0.50 * loss_riem + 0.40 * loss_bcp
    return total, {
        'awfm': round(loss_awfm.item(), 4),
        'brg': round(loss_bridge.item(), 4),
        'jpg': round(loss_jepa_pg.item(), 4),
        'riem': round(loss_riem.item(), 4),
    }


def ms_aawr_step(model: CFPIJEPAManiSkillPolicy, critic: PrivilegedAdvantageCriticMS,
                 ds: ManiSkillCDDataset, onp_pool: PoolTensorMS, rng, device, batch_size: int):
    model.encoder.eval()
    b_win = ds.sample_policy(batch_size, rng, device, augment=True, include_cf_bridge=True)
    b_mix = ds.sample_wm(batch_size // 2, rng, device)
    onp = onp_pool.sample(batch_size // 2, rng, device, augment=True)
    B, Bm, Bo = b_win['act'].shape[0], b_mix['act'].shape[0], onp['a_rec_opt'].shape[0]
    nat_w = torch.tensor([[1.0, 0.85]], device=device).expand(B, -1)
    nat_m = torch.tensor([[1.0, 0.85]], device=device).expand(Bm, -1)

    with torch.no_grad():
        zp_w = model.encoder(b_win['pc0'], b_win['st0'], b_win['task_id'])
        zp_m = model.encoder(b_mix['pc0'], b_mix['st0'], b_mix['task_id'])
        zp_o = model.encoder(onp['pc0'], onp['st0'], onp['task_id'])
        pn_w = model.norm_phys(b_win['phys_cur'])
        pn_m = model.norm_phys(b_mix['phys_cur'])
        pn_o = model.norm_phys(onp['phys_cur'])
        cc_w = model.compute_contact_cue(b_win['pc0'], b_win['st0'])
        cc_o = model.compute_contact_cue(onp['pc0'], onp['st0'])

    y_m = b_mix['labels'][:, 0]
    loss_critic = (
        F.binary_cross_entropy_with_logits(critic.forward_v(zp_m, pn_m, nat_m), y_m)
        + F.binary_cross_entropy_with_logits(critic.forward_q(zp_m, pn_m, nat_m, b_mix['act']), y_m)
        + 0.5 * F.binary_cross_entropy_with_logits(critic.forward_q(zp_o, pn_o, onp['phys_params'], onp['a_rec_opt']), torch.ones(Bo, device=device))
        + 0.5 * F.binary_cross_entropy_with_logits(critic.forward_q(zp_o, pn_o, onp['phys_params'], onp['a_fail']), torch.zeros(Bo, device=device))
    )

    with torch.no_grad():
        adv_w = torch.sigmoid(critic.forward_q(zp_w, pn_w, nat_w, b_win['act'])) - torch.sigmoid(critic.forward_v(zp_w, pn_w, nat_w))
        adv_o = torch.sigmoid(critic.forward_q(zp_o, pn_o, onp['phys_params'], onp['a_rec_opt'])) - torch.sigmoid(critic.forward_v(zp_o, pn_o, onp['phys_params']))
        w_all = torch.cat([
            torch.exp(adv_w / 0.32).clamp(0.45, 3.00),
            torch.exp(adv_o / 0.32).clamp(0.60, 3.20),
        ], dim=0)

    act_all = torch.cat([b_win['act'], onp['a_rec_opt']], dim=0)
    zp_all = torch.cat([zp_w, zp_o], dim=0)
    st_all = torch.cat([b_win['st0'], onp['st0']], dim=0)
    Na = act_all.shape[0]
    dt_all = torch.full((Na,), 0.50, device=device)
    qd_all = model._extract_qdot_prev(st_all)
    mu_z = torch.zeros((Na, model.belief_dim), device=device, dtype=zp_all.dtype)
    sig_o = torch.ones((Na, model.belief_dim), device=device, dtype=zp_all.dtype)
    ph_z = torch.zeros((Na, 2), device=device, dtype=zp_all.dtype)
    km = torch.full((Na,), 2, dtype=torch.long, device=device)
    pf = torch.zeros((Na,), dtype=torch.long, device=device)

    eps = torch.randn_like(act_all)
    tau = torch.rand(Na, device=device)
    x_t = (1.0 - tau[:, None, None]) * act_all + tau[:, None, None] * eps
    v_pred = model.dit.forward_vel(
        x_t, tau, zp_all, dt_all, use_cfpi=True,
        mu_psi=mu_z, sigma_psi=sig_o, phys_hat=ph_z, k_mode=km, probe_flag=pf,
        qdot_prev=qd_all, contact_cue=torch.cat([cc_w, cc_o], dim=0),
    )
    w_h = torch.linspace(1.6, 0.5, act_all.shape[1], device=device, dtype=v_pred.dtype).view(1, -1, 1)
    per_s = ((v_pred - (act_all - eps)).pow(2) * w_h).mean((1, 2))
    loss_actor = (w_all * per_s).mean() / w_all.mean().clamp(min=0.4)
    return loss_actor + 0.5 * loss_critic, {'aawr_act': round(loss_actor.item(), 4), 'crit': round(loss_critic.item(), 4)}


def ms_aux_sameres_step(model: CFPIJEPAManiSkillPolicy, ds: ManiSkillCDDataset,
                        onp_pool: PoolTensorMS, rng, device, batch_size: int):
    b = ds.sample_policy(batch_size, rng, device, augment=True)
    onp = onp_pool.sample(batch_size // 2, rng, device, augment=True)
    pc_a = torch.cat([b['pc0'], onp['pc0']], dim=0)
    st_a = torch.cat([b['st0'], onp['st0']], dim=0)
    tid_a = torch.cat([b['task_id'], onp['task_id']], dim=0)
    act_a = torch.cat([b['act'], onp['a_rec_opt']], dim=0)
    dt_a = torch.cat([b['dt_stride'], torch.full((onp['task_id'].shape[0],), 0.50, device=device)], dim=0)

    z_pol = model.encoder(pc_a, st_a, tid_a)
    eps = torch.randn_like(act_a)
    tau = torch.rand(act_a.shape[0], device=device)
    x_t = (1.0 - tau[:, None, None]) * act_a + tau[:, None, None] * eps
    v_pred = model.dit.forward_base(x_t, tau, z_pol, dt_a)
    loss_fm = _ms_loss(v_pred, act_a - eps)

    bw = ds.sample_wm(batch_size // 2, rng, device)
    zw = model.encoder(bw['pc0'], bw['st0'], bw['task_id'])
    cr = model.current_fut_repr(zw)
    mz = torch.zeros((zw.shape[0], model.belief_dim), device=device, dtype=zw.dtype)
    so = torch.ones((zw.shape[0], model.belief_dim), device=device, dtype=zw.dtype)
    fj, fp, _, _ = model.world.predict(zw, cr, mz, so, bw['act'], bw['task_id'], bw['dt_stride'])
    ft = model.encode_target_horizons(bw['pc_f'], bw['st_f'], bw['task_id'])
    loss_aux = F.smooth_l1_loss(fj, ft) + 0.4 * F.smooth_l1_loss(fp, model.norm_phys(bw['phys_fut']))
    return loss_fm + 0.25 * loss_aux, {'fm': round(loss_fm.item(), 4), 'aux': round(loss_aux.item(), 4)}


def ms_cfpi_distill_step(model: CFPIJEPAManiSkillPolicy, ds: ManiSkillCDDataset,
                         onp_pool: PoolTensorMS, rng, device, batch_size: int):
    model.eval()
    arm_mask = model.arm_mask.to(device)
    b = ds.sample_policy(batch_size // 2, rng, device, augment=True, include_cf_bridge=True)
    onp = onp_pool.sample(batch_size // 2, rng, device, augment=True)
    pc_a = torch.cat([onp['pc0'], b['pc0']], dim=0)
    st_a = torch.cat([onp['st0'], b['st0']], dim=0)
    tid_a = torch.cat([onp['task_id'], b['task_id']], dim=0)
    a_mix = torch.cat([onp['a_fail'], b['act']], dim=0)
    B = a_mix.shape[0]

    tau = 0.12 + 0.44 * torch.rand(B, device=device)
    x_t = (1.0 - tau[:, None, None]) * a_mix + tau[:, None, None] * torch.randn_like(a_mix)
    k_m = torch.randint(2, 5, (B,), device=device)
    p_m = (torch.rand(B, device=device) < 0.22).long()
    k_m = torch.where(p_m == 1, torch.full_like(k_m, 2), k_m)
    dt_m = torch.full((B,), 0.50, device=device)

    with torch.no_grad():
        zp = model.encoder(pc_a, st_a, tid_a)
        zw = model.wm_encoder(pc_a, st_a, tid_a)
        mp_r, sp_r, _, _ = model.belief_filter(pc_a, st_a)
        use_id = ((p_m == 0) & (torch.rand(B, device=device) < 0.50)).float().view(B, 1)
        mp = use_id * mp_r
        sp = 1.0 - use_id * (1.0 - sp_r)
        ph = use_id * model.belief_filter.phys_probe_mean(mp_r.float()).to(zp.dtype)
        cr = model.current_fut_repr(zw)
        qd = model._extract_qdot_prev(st_a)
        c_gate = model._public_contact_gate(pc_a, st_a)
        cc = model.compute_contact_cue(pc_a, st_a)

        v_mid = model.dit.forward_vel(
            x_t, torch.full((B,), 0.50, device=device), zp, dt_m, use_cfpi=True,
            mu_psi=mp, sigma_psi=sp, phys_hat=ph, k_mode=k_m, probe_flag=p_m, qdot_prev=qd, contact_cue=cc,
        )
        a0_mid = (x_t + 0.50 * v_mid).clamp(-1.0, 1.0)
        ng = model.world.evaluate_modes_nograd(
            zw, mp, sp, cr, model.belief_filter, a0_mid, tid_a, dt_m, k_m, p_m, qd, arm_mask, contact_gate=c_gate
        )
        v_c = model.dit.forward_vel(
            x_t, tau, zp, dt_m, use_cfpi=True,
            mu_psi=mp, sigma_psi=sp, phys_hat=ph, k_mode=k_m, probe_flag=p_m, qdot_prev=qd, contact_cue=cc,
        )
        a0_est = (x_t + tau[:, None, None] * v_c).clamp(-1.0, 1.0)

    gd = model.world.compute_vanishing_guidance(
        zw, mp, sp, cr, model.belief_filter, x_t, v_c, tau, tid_a, dt_m, k_m, p_m, qd, arm_mask, contact_gate=c_gate
    )
    with torch.no_grad():
        dv_teach, _, _ = model.dit.apply_vanishing_riemannian(
            x_t, gd['a0'].to(x_t.dtype), gd['g_raw'].to(x_t.dtype), gd['delta_cf'].to(x_t.dtype),
            tau, zp, mp, sp, gd['fb_sum'].to(x_t.dtype), tcd_scale=0.18,
        )
    raw_am = model.dit.amortized(x_t, a0_est, tau, zp, mp, sp, k_m, p_m, qd, ng['fb_sum'].to(x_t.dtype))
    tau_n = ((tau.view(B, 1, 1) - 0.08) / 0.80).clamp(0.0, 1.0)
    dv_stud = torch.sin(math.pi * tau_n) * torch.tanh(ng['delta_cf'].to(x_t.dtype).view(B, 1, 1) / 0.065) * raw_am
    loss = F.smooth_l1_loss(10.0 * dv_stud, 10.0 * dv_teach.detach()) + 0.15 * F.mse_loss(10.0 * dv_stud, 10.0 * dv_teach.detach())
    return loss, {'distill_x100': round(loss.item(), 4), 'dcf': round(float(ng['delta_cf'].float().mean().item()), 4)}


@torch.no_grad()
def eval_ms_cfpi_val(model: CFPIJEPAManiSkillPolicy, val_ds: ManiSkillCDDataset, device,
                     mode: str = 'cfpi', distilled: bool = False):
    model.eval()
    rng = np.random.default_rng(999)
    wp_adp = []
    for _ in range(5):
        b = val_ds.sample_policy(24, rng, device, augment=False, fixed_exec=2)
        obs = (b['pc0'], b['st0'])
        gen = torch.Generator(device=device).manual_seed(77)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            if mode == 'aux_sameres':
                pa, _ = model.sample_cfpi(obs, b['task_id'], b['dt_stride'], steps=12, mask_jepa=True, generator=gen)
            elif mode == 'aawr':
                pa, _ = model.sample_cfpi(obs, b['task_id'], b['dt_stride'], steps=12, aawr_only=True, generator=gen)
            else:
                pa, _ = model.sample_cfpi(obs, b['task_id'], b['dt_stride'], steps=12, adaptive_horizon=True, distilled=distilled, generator=gen)
        wp_adp.append(F.mse_loss(pa.float()[:, :4], b['act'][:, :4]).item())
    return {'val_wp4_adp': round(float(np.mean(wp_adp)), 5)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('cfpi', 'aawr', 'aux_sameres'), default='cfpi')
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--stack-rft-dir', type=Path,
                   default=Path('data/external_raw/data_stack_rft_v2'))
    p.add_argument('--pick-rft-dir', type=Path,
                   default=Path('data/external_raw/data_pick_rft_v2'))
    p.add_argument('--branches-pt', type=Path,
                   default=Path('data/fit_ms_cfpi_branches.pt'))
    p.add_argument('--onpolicy-pt', type=Path,
                   default=Path('data/fit_ms_cfpi_onpolicy.pt'))
    p.add_argument('--aux-ckpt', type=Path,
                   default=Path('models/maniskill3/aux_base_trunk.pt'))
    p.add_argument('--trunk-ckpt', type=Path, default=None,
                   help='Optional matched-resource clean trunk checkpoint (e.g. aux_sameres_best.pt) for Stage-2 & AAWR')
    p.add_argument('--resume-world-ckpt', type=Path, default=None,
                   help='Optional Stage-1 ManiSkill3 CFPI checkpoint to reuse pre-trained world model & belief filter')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pretrain-steps', type=int, default=4000)
    p.add_argument('--policy-steps', type=int, default=6000)
    p.add_argument('--distill-steps', type=int, default=2000)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=2026)
    a = p.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda')
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    p4_tr, p4_cf = load_phase4_ms(a.phase4_root, split='fit')
    st_fit, st_cf = load_rft_dir(a.stack_rft_dir, seed_filter=lambda s: s < 6200080)
    st_val, st_vcf = load_rft_dir(a.stack_rft_dir, seed_filter=lambda s: s >= 6200080)
    pk_fit, pk_cf = load_rft_dir(a.pick_rft_dir, seed_filter=lambda s: s < 6100080)
    pk_val, pk_vcf = load_rft_dir(a.pick_rft_dir, seed_filter=lambda s: s >= 6100080)

    def _merge(bt, bc, at, ac):
        off = len(bt)
        bt.extend(at)
        for k, v in ac.items():
            bc[k] = [x + off for x in v]

    fit_tr, fit_cf = list(p4_tr), dict(p4_cf)
    _merge(fit_tr, fit_cf, st_fit, st_cf)
    _merge(fit_tr, fit_cf, pk_fit, pk_cf)
    val_tr, val_cf = list(st_val), dict(st_vcf)
    _merge(val_tr, val_cf, pk_val, pk_vcf)

    fit_ds = ManiSkillCDDataset(fit_tr, fit_cf)
    val_ds = ManiSkillCDDataset(val_tr, val_cf)
    onp_pool = PoolTensorMS(a.onpolicy_pt, device=device)
    st_m, st_s, ph_m, ph_s = compute_norm_stats(fit_tr)

    model = CFPIJEPAManiSkillPolicy(dim=320, depth=6, horizon=HORIZON_MS_CD, num_horizons=4).to(device)
    model.set_norm_stats(st_m, st_s, ph_m, ph_s)
    aux_ck = torch.load(a.aux_ckpt, map_location=device, weights_only=False)
    rng = np.random.default_rng(a.seed)
    hist = []

    if a.mode == 'aux_sameres':
        model.freeze_world_and_load_base_policy(aux_ck['weights'])
        model.target_encoder.load_state_dict(model.encoder.state_dict())
        for p_m in list(model.encoder.parameters()) + list(model.world.parameters()) + list(model.slot_to_fut.parameters()):
            p_m.requires_grad_(True)
        for n, p_d in model.dit.named_parameters():
            if not n.startswith(('cfpi_adapter.', 'tau_riem.', 'riem_', 'amortized.')):
                p_d.requires_grad_(True)
        params = [p_x for p_x in model.parameters() if p_x.requires_grad]
        opt = torch.optim.AdamW(params, lr=1.8e-4, weight_decay=1e-4)
        ema_m = copy.deepcopy(model).eval()
        for p_e in ema_m.parameters():
            p_e.requires_grad_(False)
        best_sc = 1e9
        for step in range(1, a.policy_steps + 1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss, pd = ms_aux_sameres_step(model, fit_ds, onp_pool, rng, device, a.batch_size)
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 2.0); opt.step()
            model.update_ema(0.995)
            update_ema(ema_m, model, decay=min(0.995, (1.0 + step) / (10.0 + step)))
            if step % 1000 == 0 or step == a.policy_steps:
                vm = eval_ms_cfpi_val(ema_m, val_ds, device, mode='aux_sameres')
                hist.append(dict(mode='aux_sameres', step=step, **pd, **vm))
                print(f"[MS-AUX-SAMERES] {step}/{a.policy_steps} {pd} {vm} ({time.time()-t0:.0f}s)", flush=True)
                if vm['val_wp4_adp'] <= best_sc:
                    best_sc = vm['val_wp4_adp']
                    torch.save(dict(version='ms_cfpi_aux_sameres', weights=ema_m.state_dict(), val=vm), a.out / 'aux_sameres_best.pt')
        (a.out / 'aux_sameres_history.json').write_text(json.dumps(hist, indent=2), encoding='utf-8')
        return

    trunk_ck = torch.load(a.trunk_ckpt, map_location=device, weights_only=False) if (a.trunk_ckpt is not None and a.trunk_ckpt.exists()) else aux_ck

    if a.mode == 'aawr':
        model.freeze_world_and_load_base_policy(trunk_ck['weights'])
        critic = PrivilegedAdvantageCriticMS(dim=320, phys_dim=12, action_dim=4, horizon=HORIZON_MS_CD).to(device)
        adp_p = list(model.dit.cfpi_adapter.parameters())
        for p_a in adp_p:
            p_a.requires_grad_(True)
        params = adp_p + list(critic.parameters())
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
        ema_m = copy.deepcopy(model).eval()
        for p_e in ema_m.parameters():
            p_e.requires_grad_(False)
        best_sc = 1e9
        for step in range(1, a.policy_steps + 1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss, pd = ms_aawr_step(model, critic, fit_ds, onp_pool, rng, device, a.batch_size)
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 2.0); opt.step()
            update_ema(ema_m, model, decay=min(0.995, (1.0 + step) / (10.0 + step)))
            if step % 1000 == 0 or step == a.policy_steps:
                vm = eval_ms_cfpi_val(ema_m, val_ds, device, mode='aawr')
                hist.append(dict(mode='aawr', step=step, **pd, **vm))
                print(f"[MS-AAWR] {step}/{a.policy_steps} {pd} {vm} ({time.time()-t0:.0f}s)", flush=True)
                if vm['val_wp4_adp'] <= best_sc:
                    best_sc = vm['val_wp4_adp']
                    torch.save(dict(version='ms_cfpi_aawr', weights=ema_m.state_dict(), val=vm), a.out / 'aawr_best.pt')
        (a.out / 'aawr_history.json').write_text(json.dumps(hist, indent=2), encoding='utf-8')
        return

    # --- Full `CFPI-JEPA` + `CFPI-Distill` ---
    br_pool = PoolTensorMS(a.branches_pt, device=device)
    if a.resume_world_ckpt is not None and a.resume_world_ckpt.exists():
        print(f"[MS-CFPI] Resuming pre-trained Stage-1 world model from {a.resume_world_ckpt}...", flush=True)
        w_ck = torch.load(a.resume_world_ckpt, map_location=device, weights_only=False)['weights']
        cur_sd = model.state_dict()
        wm_prefixes = ('wm_encoder.', 'target_encoder.', 'target_proj.', 'world.', 'belief_filter.', 'slot_to_fut.', 'cur_phys_head.', 'phys_mean', 'phys_std')
        for k, v in w_ck.items():
            if k.startswith(wm_prefixes) and k in cur_sd and cur_sd[k].shape == v.shape:
                cur_sd[k] = v.clone()
        model.load_state_dict(cur_sd, strict=True)
        model.encoder.load_state_dict(model.wm_encoder.state_dict(), strict=True)
    else:
        enc_init = {k[len('encoder.'):]: v.clone() for k, v in aux_ck['weights'].items() if k.startswith('encoder.')}
        model.encoder.load_state_dict(enc_init, strict=True)
        model.target_encoder.load_state_dict(enc_init, strict=True)

        wm_p = [p_x for n, p_x in model.named_parameters() if p_x.requires_grad and not n.startswith(('dit.', 'bcp_head.'))]
        opt1 = torch.optim.AdamW(wm_p, lr=a.lr, weight_decay=1e-4)
        for step in range(1, a.pretrain_steps + 1):
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss, ld = ms_cfpi_stage1_step(model, fit_ds, br_pool, rng, device, a.batch_size)
            loss.backward(); torch.nn.utils.clip_grad_norm_(wm_p, 2.0); opt1.step()
            model.update_ema(decay=0.994)
            if step % 500 == 0 or step == a.pretrain_steps:
                print(f"[MS-CFPI] stage1 {step}/{a.pretrain_steps} loss={loss.item():.4f} {ld} ({time.time()-t0:.0f}s)", flush=True)

    model.freeze_world_and_load_base_policy(trunk_ck['weights'])
    calibrate_ms_cfpi_heads(model, br_pool, device, steps=750)
    print(f"[MS-CFPI] CALIBRATED WORLD + CLEAN TRUNK READY ({time.time()-t0:.0f}s)", flush=True)

    ref_dit = copy.deepcopy(model.dit).eval()
    for p_r in ref_dit.parameters():
        p_r.requires_grad_(False)

    s2_p = [p_x for n, p_x in model.named_parameters() if n.startswith(('dit.cfpi_adapter.', 'dit.tau_riem.', 'dit.riem_', 'bcp_head.'))]
    for p_s in s2_p:
        p_s.requires_grad_(True)
    opt2 = torch.optim.AdamW(s2_p, lr=a.lr, weight_decay=1e-4)
    ema_m = copy.deepcopy(model).eval()
    for p_e in ema_m.parameters():
        p_e.requires_grad_(False)

    best_sc = 1e9
    for step in range(1, a.policy_steps + 1):
        opt2.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            loss, pd = ms_cfpi_stage2_step(model, ref_dit, fit_ds, br_pool, onp_pool, rng, device, a.batch_size)
        loss.backward(); torch.nn.utils.clip_grad_norm_(s2_p, 2.0); opt2.step()
        update_ema(ema_m, model, decay=min(0.995, (1.0 + step) / (10.0 + step)))
        if step % 1000 == 0 or step == a.policy_steps:
            vm = eval_ms_cfpi_val(ema_m, val_ds, device, mode='cfpi')
            hist.append(dict(stage=2, step=step, elapsed_s=round(time.time() - t0, 1), **pd, **vm))
            print(f"[MS-CFPI] stage2 {step}/{a.policy_steps} {pd} {vm} ({time.time()-t0:.0f}s)", flush=True)
            if vm['val_wp4_adp'] <= best_sc:
                best_sc = vm['val_wp4_adp']
                torch.save(dict(version='ms_cfpi_jepa_v1', weights=ema_m.state_dict(), val=vm), a.out / 'cfpi_jepa_best.pt')
    model.load_state_dict(torch.load(a.out / 'cfpi_jepa_best.pt', map_location=device, weights_only=False)['weights'])

    if a.distill_steps > 0:
        for p_all in model.parameters():
            p_all.requires_grad_(False)
        am_p = list(model.dit.amortized.parameters())
        for p_am in am_p:
            p_am.requires_grad_(True)
        opt_d = torch.optim.AdamW(am_p, lr=a.lr, weight_decay=1e-4)
        for step in range(1, a.distill_steps + 1):
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss_d, dd = ms_cfpi_distill_step(model, fit_ds, onp_pool, rng, device, a.batch_size)
            loss_d.backward(); torch.nn.utils.clip_grad_norm_(am_p, 2.0); opt_d.step()
            if step % 500 == 0 or step == a.distill_steps:
                print(f"[MS-CFPI] distill {step}/{a.distill_steps} {dd} ({time.time()-t0:.0f}s)", flush=True)
        vm_fin = eval_ms_cfpi_val(model, val_ds, device, mode='cfpi', distilled=True)
        hist.append(dict(stage='distill_eval', step=a.distill_steps, **vm_fin))
        torch.save(dict(version='ms_cfpi_jepa_v1', distilled=True, weights=model.state_dict(), val=vm_fin), a.out / 'cfpi_distill_best.pt')
        print(f"[MS-CFPI] Saved distilled -> {a.out / 'cfpi_distill_best.pt'} ({vm_fin})", flush=True)

    (a.out / 'cfpi_history.json').write_text(json.dumps(hist, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
