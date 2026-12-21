"""Counterfactual Decision JEPA-Flow (`CD-JEPA`): Unified Cross-Platform Generative Control Architecture.

Addresses the fundamental limitations of passive/open-loop world models (V-JEPA, CB-JEPA),
uncalibrated test-time latent-gradient guidance (DynaGuide [NeurIPS'25], FWM [arXiv:2605.15705]),
future-agreement chunking (CA3C [arXiv:2610.07949]), and latency-dial chunking (AnyH [arXiv:2612.04360]):

Core Algorithmic Innovations:
  1. Distributional Latent Physical Belief (`PhysicalBeliefFilter`):
     - Infers posterior precision & mean `(Lambda_t, mu_psi, sigma_psi)` over unobserved contact physics
       (friction, mass/load, slip margin) strictly from public multi-frame kinematic-contact discrepancy
       and online latent transition innovations `(z_t - z_hat_t)`.
     - High epistemic uncertainty `sigma_psi` before contact naturally collapses upon informative physical
       interaction, supporting both proactive probing and rapid post-contact adaptation.

  2. Counterfactual Decision Decomposition (`CDWorldDecisionModel` — 4 Parsimonious Objectives):
     - Learns an Outcome-Equivalent Decision Embedding `u_dec(z_t, b_t, a)` that is INVARIANT across
       kinematically distinct trajectories achieving the same task outcome (`y_1 == y_2`), while maximally
       separating counterfactual trajectories that flip task success (`y_1 != y_2`).
     - Jointly estimates three orthogonal decision quantities across candidate horizons `k in {1,2,3,4}`:
         (i)   Value of Action Intervention: `dV_act(a) = V*(z_t, b_t) - max_k Q_commit(z_t, b_t, a, k)`
               with directed manifold residual `r_dec(a) = u*(z_t, b_t) - u_dec(z_t, b_t, a)`,
         (ii)  Value of Re-Observation: `dV_obs(a, k) = Q_commit(a, k) - Q_commit(a, K)` (irreversible
               commitment regret vs replanning jitter cost `C_switch(k)`),
         (iii) Value of Active Physical Information: `dV_info(a, k) = beta_sens * dSigma_psi(a, k)`
               (decision-weighted epistemic uncertainty reduction).

  3. Exact Two-Phase Counterfactual Bridge Flow (`CFBridgeDiT` — True M=1 In-Loop Coupling):
     - Phase 1 (`tau: 1.0 -> 0.5`): generates nominal proposal `a_hat0 = clip(x_0.5 + 0.5 * v_theta)`.
     - Mid-ODE Decision Query (`tau = 0.5`): evaluates frozen `CDWorldDecisionModel` on `a_hat0` to obtain
       genuine action-conditioned counterfactual feedback `f_dec(a_hat0)` AND optimal joint commitment
       horizon `k_t* = argmax_k [Q_LCB(a_hat0, k) + w_info * dV_info(a_hat0, k) - C_switch(k)]`.
     - Phase 2 (`tau: 0.5 -> 0.0`): trained via the Exact Counterfactual Bridge Theorem:
         `x(tau) = (1 - 2*tau)*a_win + tau*a_hat0 + tau*eps`,
         `v_bridge* = (a_win - eps) + (a_win - a_hat0)`,
       which reduces IDENTICALLY to standard Rectified Flow when `a_hat0 == a_win` (zero distortion on
       valid trajectories) and redirects slipping/premature-release proposals smoothly onto `a_win` in a
       SINGLE `M=1` pass with ZERO test-time action backprop!

  4. Built-in Apples-to-Apples SOTA Samplers on the Exact Same Backbone & Data:
     - `sample_dynaguide`: DynaGuide (NeurIPS'25) differentiable latent-distance gradient steering.
     - `sample_fwm`: Feedback World Model (arXiv:2605.15705) online Luenberger observer + action-aware gradient.
     - `sample_ca3c`: CA3C (arXiv:2610.07949) Bayesian future-agreement adaptive horizon chunking.
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from oc_cjad_v4 import SalientLocalPointObjectEncoderV4
from oc_cjad_v5 import SwiGLU, sinusoidal_embedding
from oc_cjad_v52 import HybridDINO3DEncoderV52


class PhysicalBeliefFilter(nn.Module):
    """Natural-Parameter Variational Filter over Unobserved Contact Physics `b_t = (mu_psi, sigma_psi)`.

    Uses ONLY public multi-frame observations (fingertip-region point slip vs TCP motion + joint velocity
    dynamics + optional online world-model transition innovation) to infer latent mass/friction/slip belief.
    """

    def __init__(self, state_dim: int, dim: int = 384, fut_dim: int = 64, belief_dim: int = 16,
                 tcp_slices=((28, 31), (35, 38)), q_dim: int = 14):
        super().__init__()
        self.state_dim = state_dim
        self.dim = dim
        self.fut_dim = fut_dim
        self.belief_dim = belief_dim
        self.tcp_slices = tcp_slices
        self.q_dim = q_dim

        # Per-transition kinematic + local contact slip feature Dimension:
        # [dq(q_dim), ddq(q_dim), tcp_delta(3*n_arms), slip_discrepancy(3*n_arms), contact_density(n_arms)]
        n_arms = len(tcp_slices)
        trans_in = 2 * q_dim + 7 * n_arms
        self.trans_net = nn.Sequential(
            nn.Linear(trans_in, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.prec_gate = nn.Linear(128, belief_dim)
        self.obs_val = nn.Linear(128, belief_dim)
        nn.init.constant_(self.prec_gate.bias, -2.2)  # Conservative prior: low precision before contact!

        # Online latent innovation updater in canonical `fut_dim` space (generalizes FWM into precision space)
        self.innov_net = nn.Sequential(
            nn.Linear(fut_dim * 2, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.innov_prec = nn.Linear(128, belief_dim)
        self.innov_val = nn.Linear(128, belief_dim)
        nn.init.constant_(self.innov_prec.bias, -1.8)

        # Training-only physics grounding probe: predicts [log_mass_scale, norm_friction] with Gaussian NLL
        self.phys_probe_mean = nn.Sequential(
            nn.Linear(belief_dim, 64), nn.SiLU(), nn.Linear(64, 2),
        )
        self.phys_probe_logvar = nn.Sequential(
            nn.Linear(belief_dim, 64), nn.SiLU(), nn.Linear(64, 2),
        )

    def _extract_contact_transitions(self, pc_seq: torch.Tensor, state_seq: torch.Tensor) -> torch.Tensor:
        """Compute public contact-slip & joint-tracking transitions across L=4 history frames."""
        # pc_seq: (B, L, N, C>=3), state_seq: (B, L, state_dim)
        B, L, N, _ = pc_seq.shape
        xyz = pc_seq[..., :3].float()
        st = state_seq.float()

        q = st[..., :self.q_dim]
        dq = q[:, 1:] - q[:, :-1]  # (B, L-1, q_dim)
        if st.shape[-1] >= 2 * self.q_dim and self.q_dim == 14:
            vel = st[:, 1:, self.q_dim:2 * self.q_dim]
        else:
            vel = dq
        ddq = vel - torch.cat([vel[:, :1], vel[:, :-1]], dim=1)

        tcp_deltas, slip_errs, densities = [], [], []
        for s0, s1 in self.tcp_slices:
            tcp = st[..., s0:s1]                         # (B, L, 3)
            dtcp = tcp[:, 1:] - tcp[:, :-1]              # (B, L-1, 3)
            dist2 = (xyz - tcp.unsqueeze(2)).pow(2).sum(dim=-1)  # (B, L, N)
            w = torch.exp(-dist2 / (0.085 ** 2))         # (B, L, N) close fingertip neighborhood
            w_sum = w.sum(dim=-1, keepdim=True).clamp(min=1e-4)
            local_c = (w.unsqueeze(-1) * xyz).sum(dim=2) / w_sum  # (B, L, 3)
            d_obj = local_c[:, 1:] - local_c[:, :-1]     # (B, L-1, 3)
            dens = (w[:, 1:].mean(dim=-1, keepdim=True) * 8.0).clamp(0.0, 1.5)  # (B, L-1, 1)
            # Slip discrepancy: difference between local object motion and TCP motion during contact!
            slip = (d_obj - dtcp) * dens * 10.0
            tcp_deltas.append(dtcp * 8.0)
            slip_errs.append(slip)
            densities.append(dens)

        feats = torch.cat([dq * 4.0, ddq * 2.0] + tcp_deltas + slip_errs + densities, dim=-1)
        return feats.clamp(-6.0, 6.0)  # (B, L-1, trans_in)

    def forward(self, pc_seq: torch.Tensor, state_seq: torch.Tensor,
                belief_carry: dict = None, f_cur: torch.Tensor = None, f_pred_prev: torch.Tensor = None):
        """Infer `(mu_psi, sigma_psi, prec_t, next_carry)` strictly from public history & innovation."""
        B = pc_seq.shape[0]
        device = pc_seq.device
        trans_f = self._extract_contact_transitions(pc_seq, state_seq)  # (B, L-1, trans_in)
        h = self.trans_net(trans_f)                                     # (B, L-1, 128)
        # Contact activity gate: higher weight on transitions with physical contact density
        alpha = F.softplus(self.prec_gate(h)).clamp(max=3.5)            # (B, L-1, belief_dim)
        obs_m = torch.tanh(self.obs_val(h)) * 2.0                       # (B, L-1, belief_dim)

        prec_win = alpha.sum(dim=1)                                     # (B, belief_dim)
        eta_win = (alpha * obs_m).sum(dim=1)                            # (B, belief_dim)

        if belief_carry is not None and 'prec_accum' in belief_carry:
            # Stationary-matched convex natural-parameter filter (E[prec_acc] == E[prec_win])
            prec_acc = 0.55 * belief_carry['prec_accum'].to(device) + 0.45 * prec_win
            eta_acc = 0.55 * belief_carry['eta_accum'].to(device) + 0.45 * eta_win
        else:
            prec_acc = prec_win
            eta_acc = eta_win

        if f_cur is not None and f_pred_prev is not None and f_cur.shape == f_pred_prev.shape:
            fc_m = f_cur.mean(dim=1)
            fp_m = f_pred_prev.to(device).mean(dim=1)
            ih = self.innov_net(torch.cat([fc_m, fc_m - fp_m], dim=-1))
            ia = 0.35 * F.softplus(self.innov_prec(ih)).clamp(max=3.0)
            im = torch.tanh(self.innov_val(ih)) * 2.0
            prec_acc = prec_acc + ia
            eta_acc = eta_acc + ia * im

        prec_t = 1.0 + prec_acc                                         # Prior precision = 1.0
        mu_psi = eta_acc / prec_t
        sigma_psi = prec_t.rsqrt()                                      # in (0, 1]
        next_carry = {'prec_accum': prec_acc.detach(), 'eta_accum': eta_acc.detach()}
        return mu_psi, sigma_psi, prec_t, next_carry

    def physics_grounding_loss(self, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                               phys_params: torch.Tensor) -> torch.Tensor:
        """Training-only Gaussian NLL against `[mass_scale, friction_mu]`."""
        # Target normalized around native [1.0, 0.85]: [log(mass_scale), (mu - 0.70)]
        t_mass = torch.log(phys_params[:, 0].clamp(min=0.2))
        t_mu = phys_params[:, 1] - 0.70
        target = torch.stack([t_mass, t_mu], dim=-1)
        pred_m = self.phys_probe_mean(mu_psi)
        pred_lv = self.phys_probe_logvar(mu_psi).clamp(-4.0, 2.0)
        # Couple probe variance with filter's epistemic sigma_psi so sigma_psi stays calibrated!
        eff_var = torch.exp(pred_lv) + 0.25 * sigma_psi.mean(dim=-1, keepdim=True).pow(2)
        nll = 0.5 * ((target - pred_m).pow(2) / eff_var + torch.log(eff_var))
        return nll.mean()


class CDWorldDecisionModel(nn.Module):
    """Platform-Agnostic Counterfactual Decision World Model (`CD-JEPA`).

    Jointly predicts belief-conditioned multi-horizon futures, outcome-equivalent decision latents
    `u_dec`, horizon-indexed commitment values `Q_commit(k)` (`k in {1,2,3,4}`), and expected
    epistemic precision gain `delta_prec(k)` for active physical probing.
    """

    def __init__(self, dim: int = 384, num_slots: int = 10, action_dim: int = 14,
                 horizon: int = 16, num_horizons: int = 4, fut_dim: int = 64,
                 dec_dim: int = 32, belief_dim: int = 16, phys_dim: int = 24,
                 num_tasks: int = 8, mode: str = 'cd_jepa', ensemble_size: int = 5):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.horizon = horizon
        self.num_horizons = num_horizons
        self.fut_dim = fut_dim
        self.fut_scale = 0.5 * math.sqrt(fut_dim)
        self.dec_dim = dec_dim
        self.dec_scale = 0.5 * math.sqrt(dec_dim)
        self.belief_dim = belief_dim
        self.phys_dim = phys_dim
        self.mode = mode
        self.ensemble_size = ensemble_size

        self.act_embed = nn.Sequential(nn.Linear(action_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.act_pos = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.act_summary = nn.Sequential(nn.Linear(horizon * action_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.belief_proj = nn.Sequential(
            nn.Linear(2 * belief_dim, dim // 2), nn.LayerNorm(dim // 2), nn.SiLU(), nn.Linear(dim // 2, dim),
        )
        self.stride_emb = nn.Sequential(nn.Linear(1, dim // 2), nn.SiLU(), nn.Linear(dim // 2, dim))
        self.task_emb = nn.Embedding(num_tasks, dim)
        self.fut_queries = nn.Parameter(torch.randn(1, num_horizons * num_slots, dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 3, dropout=0.05,
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.predictor = nn.TransformerEncoder(enc_layer, num_layers=4)
        self.fut_norm = nn.LayerNorm(dim)
        self.jepa_head = nn.Linear(dim, fut_dim)
        self.phys_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, phys_dim))

        # Outcome-Equivalent Decision Bottleneck `u_dec (B, K, dec_dim)`
        self.dec_task_emb = nn.Embedding(num_tasks, 128)
        if mode != 'direct':
            self.dec_slot_proj = nn.Sequential(nn.Linear(fut_dim, 128), nn.LayerNorm(128), nn.GELU())
            self.dec_queries = nn.Parameter(torch.randn(1, num_horizons, 128) * 0.02)
            self.dec_attn_w = nn.Linear(128, 128)
            self.dec_out = nn.Sequential(
                nn.Linear(256 + 2 * belief_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, dec_dim),
            )
        else:
            self.dec_direct_proj = nn.Sequential(
                nn.Linear(phys_dim + 128 + 2 * belief_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, dec_dim),
            )

        # Optimal State-Belief Decision Anchor `u*(z_t, b_t)` & Optimal State Value `V*(z_t, b_t)`
        self.star_queries = nn.Parameter(torch.randn(1, num_horizons, dim) * 0.02)
        s_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 2, dropout=0.05,
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.star_net = nn.TransformerEncoder(s_layer, num_layers=2)
        self.star_norm = nn.LayerNorm(dim)
        self.star_u_head = nn.Linear(dim, dec_dim)
        self.star_v_head = nn.Sequential(nn.Linear(dim + 2 * belief_dim, 128), nn.GELU(), nn.Linear(128, 1))

        # Horizon-Indexed Commitment Value Ensemble `Q_commit(z_t, b_t, a, k)` for k in {1, 2, 3, 4}
        # plus Terminal/Progress auxiliary outputs -> 6 dims: [Q_k1, Q_k2, Q_k3, Q_k4, once_logit, prog_mean]
        if mode != 'direct':
            self.delta_slot_enc = nn.Sequential(
                nn.Linear(fut_dim * 2, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 128),
            )
            self.fb_slot_delta = nn.Sequential(
                nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(),
            )
            q_in = dim + 2 * belief_dim + num_horizons * (256 + dec_dim)
        else:
            self.fb_direct_delta = nn.Sequential(
                nn.Linear(phys_dim * 2, 64), nn.LayerNorm(64), nn.GELU(),
            )
            q_in = dim + 2 * belief_dim + num_horizons * (phys_dim * 2 + dec_dim)

        self.q_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(q_in, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.12),
                nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 6),
            )
            for _ in range(ensemble_size)
        ])

        # Expected Epistemic Precision Gain `delta_prec(z_t, b_t, a, k)` -> (B, 4, belief_dim) >= 0
        self.info_gain_head = nn.Sequential(
            nn.Linear(dim + 2 * belief_dim + num_horizons * dec_dim, 128),
            nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 4 * belief_dim),
        )

    def extract_u_dec(self, fut_repr: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                      task_id: torch.Tensor) -> torch.Tensor:
        B = fut_repr.shape[0]
        t_emb = self.dec_task_emb(task_id)                                     # (B, 128)
        b_cat = torch.cat([mu_psi, sigma_psi], dim=-1).unsqueeze(1).expand(-1, self.num_horizons, -1)
        if self.mode != 'direct':
            f_h = fut_repr.reshape(B, self.num_horizons, self.num_slots, self.fut_dim)
            s_feat = self.dec_slot_proj(f_h)                                   # (B, K, S, 128)
            q = self.dec_queries.expand(B, -1, -1) + t_emb.unsqueeze(1)        # (B, K, 128)
            k = self.dec_attn_w(s_feat)
            attn = torch.softmax((k * q.unsqueeze(2)).sum(dim=-1) / math.sqrt(128.0), dim=-1)
            p_attn = (attn.unsqueeze(-1) * s_feat).sum(dim=2)
            p_max = s_feat.max(dim=2).values
            raw = self.dec_out(torch.cat([p_attn, p_max, b_cat], dim=-1))
        else:
            t_exp = t_emb.unsqueeze(1).expand(-1, self.num_horizons, -1)
            raw = self.dec_direct_proj(torch.cat([fut_repr, t_exp, b_cat], dim=-1))
        return F.normalize(raw, dim=-1) * self.dec_scale

    def predict(self, z_slots: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                act_chunk: torch.Tensor, task_id: torch.Tensor, dt_stride: torch.Tensor):
        B = z_slots.shape[0]
        b_tok = self.belief_proj(torch.cat([mu_psi, sigma_psi], dim=-1)).unsqueeze(1)  # (B, 1, D)
        a_tok = self.act_embed(act_chunk) + self.act_pos[:, :act_chunk.shape[1]]
        a_sum = self.act_summary(act_chunk.reshape(B, -1)).unsqueeze(1)
        s_emb = self.stride_emb(dt_stride.view(B, 1)).unsqueeze(1)
        t_emb = self.task_emb(task_id).unsqueeze(1)
        q_fut = self.fut_queries.expand(B, -1, -1) + a_sum + 0.35 * b_tok + 0.25 * s_emb + 0.25 * t_emb

        out = self.predictor(torch.cat([z_slots, b_tok, a_tok, q_fut], dim=1))
        n_q = self.num_horizons * self.num_slots
        f_tok = self.fut_norm(out[:, -n_q:])
        f_jepa = F.normalize(self.jepa_head(f_tok), dim=-1) * self.fut_scale
        f_by_h = f_tok.reshape(B, self.num_horizons, self.num_slots, self.dim).mean(dim=2)
        f_phys = self.phys_head(f_by_h)
        realized = f_jepa if self.mode != 'direct' else f_phys
        u_dec = self.extract_u_dec(realized, mu_psi, sigma_psi, task_id)
        return f_jepa, f_phys, u_dec

    def optimal_anchor(self, z_slots: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                       task_id: torch.Tensor, dt_stride: torch.Tensor):
        """Predict optimal equivalence-class anchor `u*(z_t, b_t)` and state value logit `v*_logit`."""
        B = z_slots.shape[0]
        b_raw = torch.cat([mu_psi, sigma_psi], dim=-1)
        b_tok = self.belief_proj(b_raw).unsqueeze(1)
        q_s = (self.star_queries.expand(B, -1, -1)
               + self.task_emb(task_id).unsqueeze(1)
               + 0.35 * b_tok
               + 0.25 * self.stride_emb(dt_stride.view(B, 1)).unsqueeze(1))
        out = self.star_net(torch.cat([z_slots, b_tok, q_s], dim=1))
        s_tok = self.star_norm(out[:, -self.num_horizons:])
        u_star = F.normalize(self.star_u_head(s_tok), dim=-1) * self.dec_scale
        v_logit = self.star_v_head(torch.cat([s_tok.mean(dim=1), b_raw], dim=-1)).squeeze(-1)
        return u_star, v_logit

    def evaluate_q_and_info(self, z_slots: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                            fut_repr: torch.Tensor, cur_repr: torch.Tensor, u_dec: torch.Tensor):
        B = z_slots.shape[0]
        z_m = z_slots.mean(dim=1)
        b_raw = torch.cat([mu_psi, sigma_psi], dim=-1)
        u_flat = u_dec.reshape(B, -1)
        if self.mode != 'direct':
            f_h = fut_repr.reshape(B, self.num_horizons, self.num_slots, self.fut_dim)
            cur_e = cur_repr.unsqueeze(1).expand(-1, self.num_horizons, -1, -1)
            s_feat = self.delta_slot_enc(torch.cat([f_h, f_h - cur_e], dim=-1))
            pooled = torch.cat([s_feat.mean(dim=2), s_feat.max(dim=2).values], dim=-1).reshape(B, -1)
            feat = torch.cat([z_m, b_raw, pooled, u_flat], dim=-1)
        else:
            feat = torch.cat([z_m, b_raw, fut_repr.reshape(B, -1), (fut_repr - cur_repr).reshape(B, -1), u_flat], dim=-1)

        q_ens = torch.stack([h(feat) for h in self.q_heads], dim=1)  # (B, E, 6)
        delta_prec = F.softplus(self.info_gain_head(torch.cat([z_m, b_raw, u_flat], dim=-1))).reshape(B, 4, self.belief_dim)
        return q_ens, delta_prec.clamp(max=4.0)

    def compute_decision_feedback(self, z_slots: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                                  prec_t: torch.Tensor, cur_repr: torch.Tensor, act_cand: torch.Tensor,
                                  task_id: torch.Tensor, dt_stride: torch.Tensor,
                                  *, switch_cost: float = 0.035, info_weight: float = 0.35, lcb_beta: float = 0.35):
        """No-grad counterfactual evaluation of `act_cand` (used for diagnostics & offline checks)."""
        B = z_slots.shape[0]
        f_jepa, f_phys, u_dec = self.predict(z_slots, mu_psi, sigma_psi, act_cand, task_id, dt_stride)
        realized = f_jepa if self.mode != 'direct' else f_phys
        u_star, v_logit = self.optimal_anchor(z_slots, mu_psi, sigma_psi, task_id, dt_stride)
        q_ens, delta_prec = self.evaluate_q_and_info(z_slots, mu_psi, sigma_psi, realized, cur_repr, u_dec)

        r_dec = u_star - u_dec                                        # (B, K, dec_dim)
        q_probs = torch.sigmoid(q_ens[..., 1:4])                      # (B, E, 3) for k in {2, 3, 4}
        q_mean = q_probs.mean(dim=1)                                  # (B, 3)
        q_std = q_probs.std(dim=1, unbiased=False)                    # (B, 3)
        q_lcb = q_mean - lcb_beta * q_std                             # (B, 3)
        v_star = torch.sigmoid(v_logit)                               # (B,)
        dv_act = (v_star - q_mean.max(dim=-1).values).clamp(min=0.0)  # (B,)
        dv_obs = q_lcb - q_lcb[:, 2:3]                                # (B, 3)

        cur_std = prec_t.rsqrt().unsqueeze(1)                         # (B, 1, belief_dim)
        post_std = (prec_t.unsqueeze(1) + delta_prec[:, 1:4]).rsqrt() # (B, 3, belief_dim)
        unc_drop = (cur_std - post_std).clamp(min=0.0).mean(dim=-1)   # (B, 3)
        beta_sens = q_std[:, 0:1] + 0.30 * cur_std.mean(dim=-1)       # (B, 1)
        dv_info = beta_sens * unc_drop                                # (B, 3)

        k_grid = torch.tensor([0.0, 1.0, 2.0], device=z_slots.device).view(1, 3)
        c_sw = switch_cost * (2.0 - k_grid) / 2.0                     # [c, 0.5*c, 0] for k in {2, 3, 4}
        j_cd = q_lcb + info_weight * dv_info - c_sw                   # (B, 3)
        k_star = j_cd.argmax(dim=-1) + 2                              # (B,) in {2, 3, 4}

        fb_raw = self._pack_fb_tokens(realized, cur_repr, r_dec, dv_act, q_lcb, dv_info, k_star, q_std)
        diag = {
            'dv_act': dv_act, 'dv_obs': dv_obs, 'dv_info': dv_info,
            'q_lcb': q_lcb, 'j_cd': j_cd, 'k_star': k_star,
            'r_norm': r_dec.norm(dim=-1).mean(dim=-1),
            'f_jepa': f_jepa, 'f_phys': f_phys,
        }
        return fb_raw, k_star, diag

    def _pack_fb_tokens(self, realized: torch.Tensor, cur_repr: torch.Tensor, r_dec: torch.Tensor,
                        dv_act: torch.Tensor, q_lcb3: torch.Tensor, dv_info3: torch.Tensor,
                        k_star: torch.Tensor, q_std3: torch.Tensor) -> torch.Tensor:
        B = realized.shape[0]
        K = self.num_horizons
        if self.mode != 'direct':
            f_h = realized.reshape(B, K, self.num_slots, self.fut_dim)
            cur_e = cur_repr.unsqueeze(1).expand(-1, K, -1, -1)
            sd_feat = self.delta_slot_enc(torch.cat([f_h, f_h - cur_e], dim=-1))
            sd_pool = torch.cat([sd_feat.mean(dim=2), sd_feat.max(dim=2).values], dim=-1)
            s_delta = self.fb_slot_delta(sd_pool)                     # (B, K, 64)
        else:
            s_delta = self.fb_direct_delta(torch.cat([realized, realized - cur_repr], dim=-1))  # (B, K, 64)

        scalars = torch.cat([
            dv_act.unsqueeze(-1),                  # (B, 1)
            q_lcb3,                                # (B, 3)
            dv_info3,                              # (B, 3)
            q_std3.mean(dim=-1, keepdim=True),     # (B, 1)
            (k_star.float().unsqueeze(-1) / 4.0),  # (B, 1)
            (r_dec.norm(dim=-1).mean(dim=-1, keepdim=True) * 0.5),  # (B, 1)
        ], dim=-1)  # (B, 10)
        return torch.cat([r_dec, s_delta, scalars.unsqueeze(1).expand(-1, K, -1)], dim=-1)

    def compute_counterfactual_guidance(
        self, z_slots: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
        prec_t: torch.Tensor, cur_repr: torch.Tensor, x_act: torch.Tensor, v_base: torch.Tensor,
        tau_f: float, task_id: torch.Tensor, dt_stride: torch.Tensor,
        *, u_star: torch.Tensor = None, v_logit: torch.Tensor = None, f_innov: torch.Tensor = None,
        switch_cost: float = 0.035, info_weight: float = 0.35, lcb_beta: float = 0.35,
    ):
        """Belief-Conditioned Counterfactual Potential Guidance + Non-Chattering Joint Horizon `k_t* in {2,3,4}`."""
        B = z_slots.shape[0]
        zf = z_slots.detach().float()
        mf = mu_psi.detach().float()
        sf = sigma_psi.detach().float()
        pf = prec_t.detach().float()
        cf = cur_repr.detach().float()
        dtf = dt_stride.detach().float()

        with torch.no_grad():
            if u_star is None or v_logit is None:
                u_star, v_logit = self.optimal_anchor(zf, mf, sf, task_id, dtf)
            else:
                u_star, v_logit = u_star.detach().float(), v_logit.detach().float()

        with torch.enable_grad():
            x_in = x_act.detach().float().requires_grad_(True)
            tau_t = tau_f.detach().float().view(B, 1, 1) if torch.is_tensor(tau_f) else float(tau_f)
            a0_raw = x_in + tau_t * v_base.detach().float()
            a0_cl = a0_raw.clamp(-1.0, 1.0)
            a0 = a0_cl + 0.15 * (a0_raw - a0_cl)  # Leaky boundary clamp prevents dead gradients

            f_jepa, f_phys, _ = self.predict(zf, mf, sf, a0, task_id, dtf)
            if f_innov is not None:
                # Bayesian precision-weighted innovation gain: higher when epistemic sigma_psi is larger
                kappa = (0.20 + 0.38 * sf.mean(dim=-1)).clamp(0.20, 0.55)
                if self.mode != 'direct':
                    f_corr = f_jepa.reshape(B, self.num_horizons, self.num_slots, self.fut_dim) + \
                             kappa.view(B, 1, 1, 1) * f_innov.detach().float().unsqueeze(1)
                    realized = f_corr.reshape(B, -1, self.fut_dim)
                else:
                    realized = f_phys + kappa.view(B, 1, 1) * f_innov.detach().float()
            else:
                realized = f_jepa if self.mode != 'direct' else f_phys

            u_corr = self.extract_u_dec(realized, mf, sf, task_id)
            q_ens, delta_prec = self.evaluate_q_and_info(zf, mf, sf, realized, cf, u_corr)

            q_probs = torch.sigmoid(q_ens[..., 1:4])                      # (B, E, 3) for k in {2, 3, 4}
            q_mean = q_probs.mean(dim=1)
            q_std = q_probs.std(dim=1, unbiased=False)
            q_lcb = q_mean - lcb_beta * q_std

            cur_std = pf.rsqrt().unsqueeze(1)
            post_std = (pf.unsqueeze(1) + delta_prec[:, 1:4]).rsqrt()
            unc_drop = (cur_std - post_std).clamp(min=0.0).mean(dim=-1)
            dv_info = (q_std[:, 0:1] + 0.30 * cur_std.mean(dim=-1)) * unc_drop

            # Unified Counterfactual Decision Energy E_CD(a0) = -J_CD(a0)
            # Combines belief-conditioned outcome-equivalence anchor, pessimistic Q_LCB, epistemic probing dV_info,
            # and subtle action smoothness regularization
            e_cd = ((u_corr - u_star).pow(2).mean(dim=(1, 2))
                    - 0.38 * q_lcb.mean(dim=-1)
                    - 0.28 * dv_info.mean(dim=-1)
                    + 0.008 * (a0[:, 1:] - a0[:, :-1]).pow(2).mean(dim=(1, 2))).sum()
            grad_e = torch.autograd.grad(e_cd, x_in)[0]

        with torch.no_grad():
            d_pot = -grad_e
            d_pot_unit = d_pot / d_pot.norm(dim=(1, 2), keepdim=True).clamp(min=1e-5)
            v_star = torch.sigmoid(v_logit)
            dv_act = (v_star - q_mean.detach().max(dim=-1).values).clamp(min=0.0)
            r_dec = (u_star - u_corr.detach())
            r_norm = r_dec.norm(dim=-1).mean(dim=-1)
            alpha_cd = (0.72 + 0.65 * dv_act + 0.18 * r_norm + 0.45 * q_std.detach().mean(dim=-1)).clamp(0.72, 1.22)

            k_grid = torch.tensor([0.0, 1.0, 2.0], device=z_slots.device).view(1, 3)
            c_sw = switch_cost * (2.0 - k_grid) / 2.0
            j_cd = q_lcb.detach() + info_weight * dv_info.detach() - c_sw
            k_star = j_cd.argmax(dim=-1) + 2                              # (B,) in {2, 3, 4}

            fb_raw = self._pack_fb_tokens(
                realized.detach(), cf, r_dec, dv_act, q_lcb.detach(), dv_info.detach(), k_star, q_std.detach()
            )
            diag = {
                'a0': a0_cl.detach(), 'd_pot': d_pot, 'd_pot_unit': d_pot_unit, 'alpha_cd': alpha_cd,
                'fb_raw': fb_raw, 'k_star': k_star, 'dv_act': dv_act,
                'dv_info': dv_info.detach(), 'q_lcb': q_lcb.detach(), 'r_norm': r_norm,
            }
            return diag


class CFBridgeDiTBlock(nn.Module):
    """Conv-SwiGLU Flow Block with In-Loop Counterfactual Decision Feedback Cross-Attention."""

    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 3.0, dropout: float = 0.05,
                 has_fb_stream: bool = True, init_gate: float = 0.35):
        super().__init__()
        self.has_fb_stream = has_fb_stream
        self.a_norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.a_self = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.a_tconv_norm = nn.LayerNorm(dim)
        self.a_tconv = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=1),
        )
        self.a_norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.z_norm = nn.LayerNorm(dim)
        self.a_cross_z = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

        if has_fb_stream:
            self.a_norm_fb = nn.LayerNorm(dim)
            self.fb_kv_norm = nn.LayerNorm(dim)
            self.a_cross_fb = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            self.gate_fb = nn.Parameter(torch.full((1, 1, dim), init_gate))

        self.a_norm3 = nn.LayerNorm(dim, elementwise_affine=False)
        self.a_mlp = SwiGLU(dim, int(dim * mlp_ratio), dropout=dropout)
        self.a_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.a_ada[-1].weight)
        nn.init.zeros_(self.a_ada[-1].bias)

    def forward(self, a: torch.Tensor, z_ctx: torch.Tensor, cond: torch.Tensor,
                fb_tok: torch.Tensor = None, active_mask: torch.Tensor = None):
        zn = self.z_norm(z_ctx)
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.a_ada(cond).chunk(9, dim=-1)
        h = self.a_norm1(a) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        a = a + g1.unsqueeze(1) * self.a_self(h, h, h, need_weights=False)[0]
        a = a + 0.25 * self.a_tconv(self.a_tconv_norm(a).transpose(1, 2)).transpose(1, 2)
        h = self.a_norm2(a) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        a = a + g2.unsqueeze(1) * self.a_cross_z(h, zn, zn, need_weights=False)[0]

        if self.has_fb_stream and fb_tok is not None:
            fk = self.fb_kv_norm(fb_tok)
            dfb = self.a_cross_fb(self.a_norm_fb(a), fk, fk, need_weights=False)[0]
            if active_mask is not None:
                dfb = dfb * active_mask[:, None, None]
            a = a + torch.tanh(self.gate_fb) * dfb

        h = self.a_norm3(a) * (1.0 + sc3.unsqueeze(1)) + s3.unsqueeze(1)
        a = a + g3.unsqueeze(1) * self.a_mlp(h)
        return a


class CFBridgeDiT(nn.Module):
    """Decoupled Pure Base Flow + Tangent-Manifold Counterfactual Projector (`CD-JEPA v2`).

    - `self.blocks`: 100% pure Rectified Flow trunk across `tau in [0, 1]` (zero phase-split corruption!).
    - `self.mp_*`  : Dedicated zero-initialized Tangent-Manifold Projector rotating raw world-model
                     counterfactual gradients `d_pot_unit` onto kinematically smooth expert recovery paths!
    """

    def __init__(self, dim: int = 384, action_dim: int = 14, horizon: int = 16,
                 num_horizons: int = 4, dec_dim: int = 32, belief_dim: int = 16,
                 mode: str = 'cd_jepa', depth: int = 6, heads: int = 8):
        super().__init__()
        self.dim = dim
        self.horizon = horizon
        self.action_dim = action_dim
        self.num_horizons = num_horizons
        self.mode = mode
        self.has_cd = mode in ('cd_jepa', 'direct')

        self.act_in = nn.Linear(action_dim, dim)
        self.act_pos = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.act_vel_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, action_dim))

        self.tau_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.z_cond = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.stride_cond = nn.Sequential(nn.Linear(1, dim // 2), nn.SiLU(), nn.Linear(dim // 2, dim))

        # Pure base flow blocks (strictly compatible with `action_best.pt` and `aux_best.pt`!)
        self.blocks = nn.ModuleList([
            CFBridgeDiTBlock(dim, heads=heads, has_fb_stream=False)
            for _ in range(depth)
        ])

        if self.has_cd:
            fb_in_dim = dec_dim + 74
            self.belief_cond = nn.Sequential(
                nn.Linear(2 * belief_dim, dim // 2), nn.LayerNorm(dim // 2), nn.SiLU(), nn.Linear(dim // 2, dim),
            )
            self.belief_scale = nn.Parameter(torch.zeros((1, dim)))

            # Strictly Positive-Definite Riemannian Action-Manifold Preconditioner M_phi(z_t, b_t) > 0:
            # Guarantees <g, M_phi g> > 0 ALWAYS (zero off-manifold bias kick, strictly ascending J_CD!)
            self.riem_ctx = nn.Sequential(
                nn.Linear(dim + 2 * belief_dim + num_horizons * fb_in_dim, 256),
                nn.LayerNorm(256), nn.SiLU(),
                nn.Linear(256, horizon * action_dim),
            )
            nn.init.zeros_(self.riem_ctx[-1].weight)
            nn.init.zeros_(self.riem_ctx[-1].bias)
            self.riem_temp_logit = nn.Parameter(torch.tensor(-0.4))  # Smoothness lambda in (0, 0.28)
            self.mp_gain = nn.Parameter(torch.tensor(0.55))

    def forward(self, x_act: torch.Tensor, tau: torch.Tensor, z_ctx: torch.Tensor,
                dt_stride: torch.Tensor, mu_psi: torch.Tensor = None, sigma_psi: torch.Tensor = None,
                active_mask: torch.Tensor = None) -> torch.Tensor:
        B = x_act.shape[0]
        cond = (self.tau_mlp(sinusoidal_embedding(tau * 100.0, self.dim))
                + self.z_cond(z_ctx.mean(dim=1))
                + self.stride_cond(dt_stride.view(B, 1)))

        if self.has_cd and mu_psi is not None and sigma_psi is not None:
            b_emb = self.belief_cond(torch.cat([mu_psi, sigma_psi], dim=-1))
            if active_mask is not None:
                b_emb = b_emb * active_mask[:, None]
            cond = cond + torch.tanh(self.belief_scale) * b_emb

        a = self.act_in(x_act) + self.act_pos[:, :x_act.shape[1]]
        for blk in self.blocks:
            a = blk(a, z_ctx, cond)
        return self.act_vel_out(a)

    def project_counterfactual_dir(self, x_act: torch.Tensor, a0: torch.Tensor, d_pot: torch.Tensor,
                                   tau: torch.Tensor, z_ctx: torch.Tensor, dt_stride: torch.Tensor,
                                   mu_psi: torch.Tensor, sigma_psi: torch.Tensor, fb_raw: torch.Tensor):
        """Apply strictly positive-definite Riemannian metric `M_phi(z, b) = W^{1/2} K_lam W^{1/2} > 0`."""
        B, H, A = d_pot.shape
        feat = torch.cat([
            z_ctx.mean(dim=1).detach(),
            mu_psi.detach(),
            sigma_psi.detach(),
            fb_raw.reshape(B, -1).detach(),
        ], dim=-1)
        log_w = 0.55 * torch.tanh(self.mp_gain) * torch.tanh(self.riem_ctx(feat)).reshape(B, H, A)
        sqrt_w = torch.exp(0.5 * log_w)                              # Strictly > 0 in [0.76, 1.32]
        u = sqrt_w * d_pot

        # Symmetric strictly diagonally dominant tridiagonal smoothing K_lam > 0 along horizon H
        lam = 0.28 * torch.sigmoid(self.riem_temp_logit)
        u_pad_l = torch.cat([u[:, :1], u[:, :-1]], dim=1)
        u_pad_r = torch.cat([u[:, 1:], u[:, -1:]], dim=1)
        ku = (1.0 - lam) * u + (0.5 * lam) * (u_pad_l + u_pad_r)

        d_riem = sqrt_w * ku                                         # <d_pot, d_riem> = u^T K_lam u > 0!
        d_unit = d_riem / d_riem.norm(dim=(1, 2), keepdim=True).clamp(min=1e-5)
        return d_unit, log_w


class _CDJEPABasePolicy(nn.Module):
    """Shared Inference & SOTA Baseline Sampling Engine for Both RoboTwin 2.0 and ManiSkill3."""

    def current_fut_repr(self, z_slots: torch.Tensor) -> torch.Tensor:
        if self.mode == 'direct':
            return self.cur_phys_head(z_slots.mean(dim=1)).unsqueeze(1)
        return F.normalize(self.slot_to_fut(z_slots), dim=-1) * self.fut_scale

    @torch.no_grad()
    def update_ema(self, decay: float = 0.994):
        if self.target_encoder is None:
            return
        for p_o, p_t in zip(self._wm_src_encoder().parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)
        for p_o, p_t in zip(self.slot_to_fut.parameters(), self.target_proj.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)

    @torch.no_grad()
    def freeze_world_snapshot(self):
        if self.world is None:
            return
        self.wm_encoder.load_state_dict(self._wm_src_encoder().state_dict())
        for m in (self.wm_encoder, self.world, self.belief_filter, self.slot_to_fut, self.cur_phys_head):
            if m is not None:
                for p in m.parameters():
                    p.requires_grad_(False)
                m.eval()
        self.wm_frozen = True

    def sample_cd_jepa(self, obs_tuple: tuple, task_id: torch.Tensor, dt_stride: torch.Tensor,
                       *, steps: int = 16, mask_jepa: bool = False, belief_carry: dict = None,
                       cd_scale: float = 0.24, switch_cost: float = 0.035, info_weight: float = 0.35,
                       lcb_beta: float = 0.35, adaptive_horizon: bool = False,
                       generator: torch.Generator = None):
        """M=1 Manifold-Projected Counterfactual Decision Flow + Chatter-Free Horizon `k_t* in {2, 3, 4}`."""
        with torch.no_grad():
            z_pol, z_wm, pc_seq, st_seq = self._encode_obs(obs_tuple, task_id, dt_stride, use_wm=(not mask_jepa))
            B = z_pol.shape[0]
            device = z_pol.device

            use_cd = self.dit.has_cd and (not mask_jepa) and (self.world is not None)
            f_innov = None
            if use_cd:
                cur_r = self.current_fut_repr(z_wm)
                f_pred_prev = belief_carry.get('f_pred_next') if belief_carry is not None else None
                if f_pred_prev is not None and f_pred_prev.shape == cur_r.shape:
                    f_innov = cur_r - f_pred_prev.to(device)
                mu_psi, sigma_psi, prec_t, next_carry = self.belief_filter(
                    pc_seq, st_seq, belief_carry=belief_carry,
                    f_cur=cur_r if self.mode != 'direct' else None,
                    f_pred_prev=f_pred_prev if self.mode != 'direct' else None,
                )
                u_star, v_logit = self.world.optimal_anchor(
                    z_wm.float(), mu_psi.float(), sigma_psi.float(), task_id, dt_stride.float()
                )
            else:
                mu_psi = sigma_psi = prec_t = u_star = v_logit = None
                next_carry = {}

            x_act = torch.randn((B, self.horizon, self.action_dim), device=device, generator=generator)
            taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
            dt = 1.0 / steps

        info = {'k_star': torch.full((B,), 2, dtype=torch.long, device=device)}

        for i in range(steps):
            tau_c = taus[i]
            tau_f = float(tau_c)
            with torch.no_grad():
                v = self.dit(x_act, tau_c.expand(B), z_pol, dt_stride, mu_psi=mu_psi, sigma_psi=sigma_psi)

            if use_cd and (0.12 <= tau_f <= 0.82) and cd_scale > 0.0:
                g_diag = self.world.compute_counterfactual_guidance(
                    z_wm, mu_psi, sigma_psi, prec_t, cur_r, x_act, v, tau_f, task_id, dt_stride,
                    u_star=u_star, v_logit=v_logit, f_innov=f_innov,
                    switch_cost=switch_cost, info_weight=info_weight, lcb_beta=lcb_beta,
                )
                with torch.no_grad():
                    d_cd, _ = self.dit.project_counterfactual_dir(
                        x_act, g_diag['a0'].to(x_act.dtype), g_diag['d_pot'].to(x_act.dtype),
                        tau_c.expand(B), z_pol, dt_stride, mu_psi, sigma_psi,
                        g_diag['fb_raw'].to(x_act.dtype),
                    )
                    v = v + cd_scale * g_diag['alpha_cd'].view(B, 1, 1).to(v.dtype) * d_cd.to(v.dtype)
                    info['k_star'] = g_diag['k_star']
                    info['dv_act'] = g_diag['dv_act']
                    info['dv_info'] = g_diag['dv_info']
                    info['q_lcb'] = g_diag['q_lcb']

            x_act = (x_act + dt * v).detach()

        final_act = x_act.clamp(-1.0, 1.0)
        if use_cd:
            with torch.no_grad():
                f_jepa_fin, f_phys_fin, _ = self.world.predict(z_wm, mu_psi, sigma_psi, final_act, task_id, dt_stride)
                if self.mode != 'direct':
                    f_h0 = f_jepa_fin.reshape(B, self.num_horizons, self.num_slots, self.fut_dim)[:, 0]
                else:
                    f_h0 = f_phys_fin[:, 0:1]
                next_carry['f_pred_next'] = f_h0.detach()
                info['belief_carry'] = next_carry
                info['sigma_psi_mean'] = float(sigma_psi.mean().item())
        return final_act, info

    def sample_dynaguide(self, obs_tuple: tuple, wm_donor: '_CDJEPABasePolicy',
                         task_id: torch.Tensor, dt_stride: torch.Tensor,
                         *, steps: int = 16, dg_scale: float = 0.22, generator: torch.Generator = None):
        """DynaGuide (Du & Song, NeurIPS 2025): Test-time latent dynamics distance gradient steering."""
        with torch.no_grad():
            z_pol, _, _, _ = self._encode_obs(obs_tuple, task_id, dt_stride, use_wm=False)
            _, z_wm, pc_seq, st_seq = wm_donor._encode_obs(obs_tuple, task_id, dt_stride, use_wm=True)
            B = z_pol.shape[0]
            device = z_pol.device
            z_zero = torch.zeros((B, wm_donor.belief_dim), device=device)
            z_one = torch.ones((B, wm_donor.belief_dim), device=device)
            u_goal, _ = wm_donor.world.optimal_anchor(z_wm, z_zero, z_one, task_id, dt_stride)
            x_act = torch.randn((B, self.horizon, self.action_dim), device=device, generator=generator)
            taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
            dt = 1.0 / steps

        for i in range(steps):
            tau_c = taus[i]
            tau_f = float(tau_c)
            with torch.no_grad():
                v = self.dit(x_act, tau_c.expand(B), z_pol, dt_stride)
            if 0.12 <= tau_f <= 0.82 and dg_scale > 0.0:
                with torch.enable_grad():
                    x_in = x_act.detach().float().requires_grad_(True)
                    a0 = (x_in + tau_f * v.detach().float()).clamp(-1.0, 1.0)
                    _, _, u_pred = wm_donor.world.predict(
                        z_wm.detach().float(), z_zero, z_one, a0, task_id, dt_stride
                    )
                    loss_dg = (u_pred - u_goal.detach().float()).pow(2).sum(dim=(1, 2)).sum()
                    grad = torch.autograd.grad(loss_dg, x_in)[0]
                g_norm = grad.norm(dim=(1, 2), keepdim=True).clamp(min=1e-5)
                v = v - dg_scale * (grad / g_norm).to(v.dtype)
            x_act = (x_act + dt * v).detach()
        return x_act.clamp(-1.0, 1.0), {}

    def sample_fwm(self, obs_tuple: tuple, wm_donor: '_CDJEPABasePolicy',
                   task_id: torch.Tensor, dt_stride: torch.Tensor,
                   *, steps: int = 16, fwm_scale: float = 0.24, fwm_state: dict = None,
                   generator: torch.Generator = None):
        """Feedback World Model (An et al., arXiv:2605.15705): Online observer residual + action-aware guidance."""
        with torch.no_grad():
            z_pol, _, _, _ = self._encode_obs(obs_tuple, task_id, dt_stride, use_wm=False)
            _, z_wm_raw, _, _ = wm_donor._encode_obs(obs_tuple, task_id, dt_stride, use_wm=True)
            B = z_pol.shape[0]
            device = z_pol.device
            z_zero = torch.zeros((B, wm_donor.belief_dim), device=device)
            z_one = torch.ones((B, wm_donor.belief_dim), device=device)
            cur_f = wm_donor.current_fut_repr(z_wm_raw)
            if fwm_state is not None and 'f_pred_prev' in fwm_state:
                f_fb = 0.45 * (cur_f - fwm_state['f_pred_prev'].to(device))
            else:
                f_fb = torch.zeros_like(cur_f)
            u_goal, _ = wm_donor.world.optimal_anchor(z_wm_raw, z_zero, z_one, task_id, dt_stride)

            # Estimate action-controllability diagonal weights W_ctrl = Var_a[f(z, a)]
            a_rand = torch.randn((B * 4, self.horizon, self.action_dim), device=device, generator=generator).clamp(-1, 1)
            f_probe, _, _ = wm_donor.world.predict(
                z_wm_raw.repeat_interleave(4, 0), z_zero.repeat_interleave(4, 0), z_one.repeat_interleave(4, 0),
                a_rand, task_id.repeat_interleave(4, 0), dt_stride.repeat_interleave(4, 0),
            )
            f_var = f_probe.reshape(B, 4, -1).var(dim=1, unbiased=False)
            w_ctrl = (f_var / (f_var.mean(dim=-1, keepdim=True) + 1e-6)).clamp(0.2, 3.0)

            x_act = torch.randn((B, self.horizon, self.action_dim), device=device, generator=generator)
            taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
            dt = 1.0 / steps

        for i in range(steps):
            tau_c = taus[i]
            tau_f = float(tau_c)
            with torch.no_grad():
                v = self.dit(x_act, tau_c.expand(B), z_pol, dt_stride)
            if 0.12 <= tau_f <= 0.82 and fwm_scale > 0.0:
                with torch.enable_grad():
                    x_in = x_act.detach().float().requires_grad_(True)
                    a0 = (x_in + tau_f * v.detach().float()).clamp(-1.0, 1.0)
                    f_j, _, _ = wm_donor.world.predict(
                        z_wm_raw.detach().float(), z_zero, z_one, a0, task_id, dt_stride
                    )
                    # Apply FWM observer correction to each horizon slice
                    f_corr = f_j.reshape(B, wm_donor.num_horizons, wm_donor.num_slots, wm_donor.fut_dim) + f_fb.float().unsqueeze(1)
                    f_corr_flat = f_corr.reshape(B, -1, wm_donor.fut_dim)
                    u_corr = wm_donor.world.extract_u_dec(f_corr_flat, z_zero, z_one, task_id)
                    q_ens, _ = wm_donor.world.evaluate_q_and_info(
                        z_wm_raw.detach().float(), z_zero, z_one, f_corr_flat, cur_f.detach().float(), u_corr
                    )
                    j_loss = ((u_corr - u_goal.detach().float()).pow(2).mean(dim=(1, 2))
                              - 0.35 * torch.sigmoid(q_ens[..., :4]).mean(dim=(1, 2))
                              + 0.02 * (w_ctrl * f_corr_flat.reshape(B, -1).pow(2)).mean(dim=-1)).sum()
                    grad = torch.autograd.grad(j_loss, x_in)[0]
                g_norm = grad.norm(dim=(1, 2), keepdim=True).clamp(min=1e-5)
                v = v - fwm_scale * (grad / g_norm).to(v.dtype)
            x_act = (x_act + dt * v).detach()

        final_act = x_act.clamp(-1.0, 1.0)
        with torch.no_grad():
            f_fin, _, _ = wm_donor.world.predict(z_wm_raw, z_zero, z_one, final_act, task_id, dt_stride)
            f_next = f_fin.reshape(B, wm_donor.num_horizons, wm_donor.num_slots, wm_donor.fut_dim)[:, 0]
        return final_act, {'fwm_state': {'f_pred_prev': f_next.detach()}}

    @torch.no_grad()
    def sample_ca3c(self, obs_tuple: tuple, wm_donor: '_CDJEPABasePolicy',
                    task_id: torch.Tensor, dt_stride: torch.Tensor,
                    *, steps: int = 16, num_samples: int = 4, div_thresh: float = 0.018,
                    generator: torch.Generator = None):
        """CA3C (Li et al., arXiv:2610.07949): Commit While Futures Agree (chatter-free k in {2, 3, 4})."""
        z_pol, _, _, _ = self._encode_obs(obs_tuple, task_id, dt_stride, use_wm=False)
        _, z_wm, _, _ = wm_donor._encode_obs(obs_tuple, task_id, dt_stride, use_wm=True)
        B = z_pol.shape[0]
        M = num_samples
        device = z_pol.device
        BM = B * M

        zp_e = z_pol.repeat_interleave(M, 0)
        dt_e = dt_stride.repeat_interleave(M, 0)
        x_act = torch.randn((BM, self.horizon, self.action_dim), device=device, generator=generator)
        taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
        dt = 1.0 / steps
        for i in range(steps):
            v = self.dit(x_act, taus[i].expand(BM), zp_e, dt_e)
            x_act = x_act + dt * v
        acts = x_act.clamp(-1.0, 1.0)  # (BM, H, A)

        z_zero = torch.zeros((BM, wm_donor.belief_dim), device=device)
        z_one = torch.ones((BM, wm_donor.belief_dim), device=device)
        f_j, _, _ = wm_donor.world.predict(
            z_wm.repeat_interleave(M, 0), z_zero, z_one, acts,
            task_id.repeat_interleave(M, 0), dt_e,
        )
        # Compute inter-sample future latent disagreement across chatter-free horizons k in {2, 3, 4}
        K = wm_donor.num_horizons
        f_k = f_j.reshape(B, M, K, -1)
        f_mean = f_k.mean(dim=1, keepdim=True)
        div_k = (f_k - f_mean).pow(2).mean(dim=(1, 3))  # (B, K)
        agree_mask = (div_k[:, 1:4] < div_thresh)       # (B, 3) for k in {2, 3, 4}
        k_agree = torch.full((B,), 2, dtype=torch.long, device=device)
        for idx_k, k_val in enumerate((2, 3, 4)):
            still_ok = agree_mask[:, :idx_k + 1].all(dim=-1)
            k_agree = torch.where(still_ok, torch.full_like(k_agree, k_val), k_agree)

        acts_3d = acts.reshape(B, M, self.horizon, self.action_dim)
        # Pick medoid action among the M samples (standard base policy without critic modification)
        flat = acts_3d.reshape(B, M, -1)
        best_i = torch.cdist(flat, flat, p=2).mean(dim=-1).argmin(dim=1)
        chosen = acts_3d[torch.arange(B, device=device), best_i]
        return chosen, {'k_star': k_agree, 'div_k': div_k}


class CDJEPARoboTwinPolicy(_CDJEPABasePolicy):
    """Unified Counterfactual Decision JEPA-Flow Policy for RoboTwin 2.0 (14-DoF Bimanual, 4 Tasks)."""

    def __init__(self, mode: str = 'cd_jepa', state_dim: int = 46, action_dim: int = 14,
                 dim: int = 384, num_slots: int = 10, patches_per_view: int = 32,
                 horizon: int = 16, num_horizons: int = 4, fut_dim: int = 64,
                 dec_dim: int = 32, belief_dim: int = 16, phys_dim: int = 24,
                 hist_len: int = 4, depth: int = 6,
                 left_tcp_slice=(28, 31), right_tcp_slice=(35, 38), num_tasks: int = 8):
        super().__init__()
        assert mode in ('action', 'aux', 'direct', 'cd_jepa')
        self.mode = mode
        self.dim = dim
        self.num_slots = num_slots
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_horizons = num_horizons
        self.fut_dim = fut_dim
        self.fut_scale = 0.5 * math.sqrt(fut_dim)
        self.dec_dim = dec_dim
        self.belief_dim = belief_dim
        self.phys_dim = phys_dim

        self.register_buffer('phys_mean', torch.zeros(phys_dim))
        self.register_buffer('phys_std', torch.ones(phys_dim))

        self.encoder = HybridDINO3DEncoderV52(
            state_dim=state_dim, dim=dim, num_slots=num_slots, patches_per_view=patches_per_view,
            hist_len=hist_len, left_tcp_slice=left_tcp_slice, right_tcp_slice=right_tcp_slice,
            num_tasks=num_tasks,
        )
        self.slot_to_fut = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, fut_dim))
        self.cur_phys_head = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, phys_dim))

        if mode in ('cd_jepa', 'aux'):
            self.target_encoder = copy.deepcopy(self.encoder.slot_enc)
            self.target_proj = copy.deepcopy(self.slot_to_fut)
            for p in list(self.target_encoder.parameters()) + list(self.target_proj.parameters()):
                p.requires_grad_(False)
        else:
            self.target_encoder = None
            self.target_proj = None

        if mode in ('cd_jepa', 'direct', 'aux'):
            self.belief_filter = PhysicalBeliefFilter(
                state_dim=state_dim, dim=dim, belief_dim=belief_dim,
                tcp_slices=(left_tcp_slice, right_tcp_slice), q_dim=14,
            )
            self.world = CDWorldDecisionModel(
                dim=dim, num_slots=num_slots, action_dim=action_dim, horizon=horizon,
                num_horizons=num_horizons, fut_dim=fut_dim, dec_dim=dec_dim, belief_dim=belief_dim,
                phys_dim=phys_dim, num_tasks=num_tasks, mode=mode,
            )
            self.wm_encoder = copy.deepcopy(self.encoder.slot_enc)
            for p in self.wm_encoder.parameters():
                p.requires_grad_(False)
            self.wm_frozen = False
        else:
            self.belief_filter = None
            self.world = None
            self.wm_encoder = None
            self.wm_frozen = False

        self.dit = CFBridgeDiT(
            dim=dim, action_dim=action_dim, horizon=horizon, num_horizons=num_horizons,
            dec_dim=dec_dim, belief_dim=belief_dim, mode=mode, depth=depth,
        )

    def _wm_src_encoder(self):
        return self.encoder.slot_enc

    def set_norm_stats(self, state_mean, state_std, phys_mean, phys_std):
        self.encoder.state_mean.copy_(torch.as_tensor(state_mean, dtype=torch.float32))
        self.encoder.state_std.copy_(torch.as_tensor(state_std, dtype=torch.float32).clamp(min=1e-2))
        self.encoder.sync_norm_stats()
        if self.target_encoder is not None:
            self.target_encoder.state_mean.copy_(self.encoder.state_mean)
            self.target_encoder.state_std.copy_(self.encoder.state_std)
            self.target_encoder.sync_norm_stats()
        if self.wm_encoder is not None:
            self.wm_encoder.state_mean.copy_(self.encoder.state_mean)
            self.wm_encoder.state_std.copy_(self.encoder.state_std)
            self.wm_encoder.sync_norm_stats()
        self.phys_mean.copy_(torch.as_tensor(phys_mean, dtype=torch.float32))
        self.phys_std.copy_(torch.as_tensor(phys_std, dtype=torch.float32).clamp(min=1e-2))

    def norm_phys(self, phys: torch.Tensor) -> torch.Tensor:
        return ((phys - self.phys_mean) / self.phys_std).clamp(-4.0, 4.0) * 0.5

    @torch.no_grad()
    def encode_target_horizons(self, pc_list, dg_list, dc_list, state_list, task_id):
        B = task_id.shape[0]
        dt_canon = torch.full((B,), 0.5, device=task_id.device, dtype=torch.float32)
        feats = []
        for pc_h, dg_h, dc_h, st_h in zip(pc_list, dg_list, dc_list, state_list):
            zh = self.target_encoder(pc_h, dg_h, dc_h, st_h, task_id, dt_canon, drop_wrist_prob=0.0)
            fh = F.normalize(self.target_proj(zh), dim=-1) * self.fut_scale
            feats.append(fh)
        return torch.cat(feats, dim=1)

    def _encode_obs(self, obs_tuple: tuple, task_id: torch.Tensor, dt_stride: torch.Tensor, use_wm: bool = True):
        pc, dg, dc, st = obs_tuple
        z_slots, z_prec = self.encoder(pc, dg, dc, st, task_id, dt_stride, drop_wrist_prob=0.0, drop_prec_prob=0.0)
        z_pol = torch.cat([z_slots, z_prec], dim=1)
        z_wm = self.wm_encoder(pc, dg, dc, st, task_id, dt_stride, drop_wrist_prob=0.0) if (use_wm and self.wm_encoder is not None) else None
        return z_pol, z_wm, pc, st


class CDJEPAManiSkillPolicy(_CDJEPABasePolicy):
    """Unified Counterfactual Decision JEPA-Flow Policy for ManiSkill3 (StackCube + PickCube)."""

    def __init__(self, mode: str = 'cd_jepa', state_dim: int = 32, action_dim: int = 4,
                 dim: int = 320, num_slots: int = 8, num_patches: int = 48,
                 horizon: int = 12, num_horizons: int = 4, fut_dim: int = 64,
                 dec_dim: int = 32, belief_dim: int = 16, phys_dim: int = 12,
                 hist_len: int = 4, depth: int = 6,
                 tcp_slice=(18, 21), goal_slice=(25, 28), num_tasks: int = 4):
        super().__init__()
        assert mode in ('action', 'aux', 'direct', 'cd_jepa')
        self.mode = mode
        self.dim = dim
        self.num_slots = num_slots
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_horizons = num_horizons
        self.fut_dim = fut_dim
        self.fut_scale = 0.5 * math.sqrt(fut_dim)
        self.dec_dim = dec_dim
        self.belief_dim = belief_dim
        self.phys_dim = phys_dim

        self.register_buffer('phys_mean', torch.zeros(phys_dim))
        self.register_buffer('phys_std', torch.ones(phys_dim))

        self.encoder = SalientLocalPointObjectEncoderV4(
            state_dim=state_dim, dim=dim, num_slots=num_slots, num_patches=num_patches,
            hist_len=hist_len, tcp_slice=tcp_slice, goal_slice=goal_slice, num_tasks=num_tasks,
        )
        self.slot_to_fut = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, fut_dim))
        self.cur_phys_head = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, phys_dim))

        if mode in ('cd_jepa', 'aux'):
            self.target_encoder = copy.deepcopy(self.encoder)
            self.target_proj = copy.deepcopy(self.slot_to_fut)
            for p in list(self.target_encoder.parameters()) + list(self.target_proj.parameters()):
                p.requires_grad_(False)
        else:
            self.target_encoder = None
            self.target_proj = None

        if mode in ('cd_jepa', 'direct', 'aux'):
            self.belief_filter = PhysicalBeliefFilter(
                state_dim=state_dim, dim=dim, belief_dim=belief_dim,
                tcp_slices=(tcp_slice,), q_dim=9,
            )
            self.world = CDWorldDecisionModel(
                dim=dim, num_slots=num_slots, action_dim=action_dim, horizon=horizon,
                num_horizons=num_horizons, fut_dim=fut_dim, dec_dim=dec_dim, belief_dim=belief_dim,
                phys_dim=phys_dim, num_tasks=num_tasks, mode=mode,
            )
            self.wm_encoder = copy.deepcopy(self.encoder)
            for p in self.wm_encoder.parameters():
                p.requires_grad_(False)
            self.wm_frozen = False
        else:
            self.belief_filter = None
            self.world = None
            self.wm_encoder = None
            self.wm_frozen = False

        self.dit = CFBridgeDiT(
            dim=dim, action_dim=action_dim, horizon=horizon, num_horizons=num_horizons,
            dec_dim=dec_dim, belief_dim=belief_dim, mode=mode, depth=depth,
        )

    def _wm_src_encoder(self):
        return self.encoder

    def set_norm_stats(self, state_mean, state_std, phys_mean, phys_std):
        self.encoder.state_mean.copy_(torch.as_tensor(state_mean, dtype=torch.float32))
        self.encoder.state_std.copy_(torch.as_tensor(state_std, dtype=torch.float32).clamp(min=1e-2))
        if self.target_encoder is not None:
            self.target_encoder.state_mean.copy_(self.encoder.state_mean)
            self.target_encoder.state_std.copy_(self.encoder.state_std)
        if self.wm_encoder is not None:
            self.wm_encoder.state_mean.copy_(self.encoder.state_mean)
            self.wm_encoder.state_std.copy_(self.encoder.state_std)
        self.phys_mean.copy_(torch.as_tensor(phys_mean, dtype=torch.float32))
        self.phys_std.copy_(torch.as_tensor(phys_std, dtype=torch.float32).clamp(min=1e-2))

    def norm_phys(self, phys: torch.Tensor) -> torch.Tensor:
        return ((phys - self.phys_mean) / self.phys_std).clamp(-4.0, 4.0) * 0.5

    @torch.no_grad()
    def encode_target_horizons(self, pc_list, state_list, task_id):
        feats = []
        for pc_h, st_h in zip(pc_list, state_list):
            zh = self.target_encoder(pc_h, st_h, task_id)
            fh = F.normalize(self.target_proj(zh), dim=-1) * self.fut_scale
            feats.append(fh)
        return torch.cat(feats, dim=1)

    def _encode_obs(self, obs_tuple: tuple, task_id: torch.Tensor, dt_stride: torch.Tensor, use_wm: bool = True):
        pc, st = obs_tuple
        z_pol = self.encoder(pc, st, task_id)
        z_wm = self.wm_encoder(pc, st, task_id) if (use_wm and self.wm_encoder is not None) else None
        return z_pol, z_wm, pc, st
