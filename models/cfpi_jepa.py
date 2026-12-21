"""Counterfactual Policy-Improving JEPA-Flow (`CFPI-JEPA` & `CFPI-Distill`):
Unified Generative Control via JEPA Quotient-Advantage Policy Improvement, On-Policy Counterfactual
Flow Redirection, Differentiable World-Model Rollout Regularization, and Regret-Directed Active Probing.

Advances beyond test-time-only world-model guidance (`CD-JEPA`, `TCD-JEPA`, `TCD-CI`, `DynaGuide`, `FWM`),
scalar privileged-critic AWR (`AAWR`, 2025/2026), offline context-redirection (`RedFlow`, arXiv:2607.27782),
test-time self-imitation (`ReGuide`, arXiv:2606.28939), and two-stage poke-then-strike RL (`Poke & Strike`, CoRL'25):

  1. JEPA-Grounded Counterfactual Policy Improvement (`CFPIPolicyImproverAdapter` + 3 Coupled Losses):
     - Eliminates `TCD-CI`'s `k=2, probe=0` zero-gate bottleneck by training a full-mode belief-, horizon-,
       and innovation-conditioned residual flow field `dv_CFPI(x_tau, tau | z_t, b_t, psi_hat, f_innov, k, p)`
       active across ALL modes `(k in {2,3,4}, p in {0,1})`.
     - Jointly optimized via:
         (a) JEPA Quotient-Subspace Counterfactual Advantage Weighting (`A_JEPA` in outcome-invariant `u_out`,
             preserving generative multimodality across outcome-equivalent paths unlike scalar `AAWR`),
         (b) On-Policy Failure-to-Recovery Counterfactual Bridge Redirection (`x_tilde_tau` corrupted toward
             real policy failure `a_fail` and redirected onto physics-conditioned recovery `a_rec*(psi)` gated
             by JEPA outcome bifurcation severity `Gamma_JEPA`),
         (c) Differentiable In-Training JEPA World-Model Rollout Policy Gradient (`grad_theta E_JEPA(a0_hat)`
             with trust-region regularization `||dv_CFPI||^2`), internalizing counterfactual improvement into
             the forward flow prior to distillation.

  2. Privileged Physics-Bifurcation Regret & Alignment-Risk Active Probing (`VoI_CFPI`):
     - Predicts counterfactual physics-ignorance regret `R_Psi(z_t, u_info)` and millimeter geometric alignment
       perturbation risk `C_align(z_t, u_out)` supervised from a training-only Privileged Physics Teacher.
     - Replaces blind epistemic-threshold probing (`sigma_psi > 0.72`) with multiplicative Raiffa VoI:
         `VoI_CFPI = dV_mech + (0.25 + 0.75*sigma_psi)*dV_causal_info_+ + 0.85*R_Psi*(sigma_psi - 0.55)_+ - 0.85*C_align`,
       automatically suppressing useless/harmful probing on geometry-dominated states (`stamp_seal`, final
       millimeter placement) while triggering zero-rotation axial load probing on physics-ambiguous contact states.

  3. Exact Pre-Probe Causal Intervention Invariance & Cross-Platform Unification:
     - Unifies `CausalPhysicalBeliefFilter` across BOTH 14-DoF Bimanual RoboTwin 2.0 and 4-DoF ManiSkill3.
     - Enforces neutral prior `(mu_psi=0, sigma_psi=1, psi_hat=0, f_innov=None)` prior to probing or under
       `mask_phys_info=True`, guaranteeing `max|a_real - a_mask| == 0.0` at probe onset while driving
       physics-divergent post-probe trajectories (`CFPI-Full` vs `CFPI-Probe-Mask`).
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

from cd_jepa import CFBridgeDiTBlock
from oc_cjad_v4 import SalientLocalPointObjectEncoderV4
from oc_cjad_v5 import SwiGLU, sinusoidal_embedding
from oc_cjad_v52 import HybridDINO3DEncoderV52
from tcd_jepa import BCPContinuationModule, huber_hinge, orth_covariance_loss


class UnifiedCausalBeliefFilter(nn.Module):
    """Cross-Platform Fingertip-Aligned & Action-Response Interventional Physical Belief Filter.

    Supports both:
      - RoboTwin 2.0 (`grip_in_01=True`, `tip_offset=0.155`, dual-arm `quat_slices`)
      - ManiSkill3   (`grip_in_01=False`, `tip_offset=0.0`, single-arm TCP `st[..., 18:21]`, `grip_slice=(31, 32)`)
    """

    def __init__(self, state_dim: int, action_dim: int, dim: int = 384, fut_dim: int = 64,
                 belief_dim: int = 16, num_slots: int = 10, tcp_slices=((28, 31), (35, 38)),
                 quat_slices=((31, 35), (38, 42)), grip_slice=(42, 44), grip_in_01: bool = True,
                 tip_offset: float = 0.155, q_dim: int = 14):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.dim = dim
        self.fut_dim = fut_dim
        self.belief_dim = belief_dim
        self.num_slots = num_slots
        self.tcp_slices = tcp_slices
        self.quat_slices = quat_slices
        self.grip_slice = grip_slice
        self.grip_in_01 = bool(grip_in_01)
        self.tip_offset = float(tip_offset)  # 从 TCP 沿夹爪 x 轴到指尖的距离
        self.q_dim = q_dim  # 关节位置维度，双臂共 14

        n_arms = len(tcp_slices)   # 臂数：RoboTwin 是 2，ManiSkill 是 1
        trans_in = 2 * q_dim + 9 * n_arms  # 每只手贡献9个纬度（指尖3、滑移3、下垂1、点密度1、夹爪闭合度1）
        self.trans_net = nn.Sequential(
            nn.Linear(trans_in, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.prec_gate = nn.Linear(128, belief_dim)  # 每一步观测的"精度"（可信度）
        self.obs_val = nn.Linear(128, belief_dim)    # 每一步观测给出的"信念值"
        nn.init.constant_(self.prec_gate.bias, -2.0)  
        # 偏置初始化为 -2，经过 softplus 后约为 0.127。也就是说训练初期每一步观测的精度很低，信念几乎停在先验上，不会被噪声带偏
        self.act_resp_net = nn.Sequential(
            nn.Linear(2 * action_dim + 4 * n_arms, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Linear(96, 96), nn.SiLU(),
        )  # action_dim：上一步指令/实际 − 指令"的残差
        self.act_resp_prec = nn.Linear(96, belief_dim)
        self.act_resp_val = nn.Linear(96, belief_dim)
        nn.init.constant_(self.act_resp_prec.bias, -2.0)  # 动作相应编码器

        self.innov_net = nn.Sequential(
            nn.Linear(fut_dim * 2 + num_slots, 128), nn.LayerNorm(128), nn.SiLU(),
        )  # fut_dim：当前特征的槽位均值/预测误差的槽位均值 num_slots:每个槽位的误差范数
        self.innov_prec = nn.Linear(128, belief_dim)
        self.innov_val = nn.Linear(128, belief_dim)
        nn.init.constant_(self.innov_prec.bias, -1.6)  # 预测误差
        # 从信念均值回归 2 个物理量（log 质量、摩擦）的均值和对数方差，用来把信念"锚定"到真实物理参数上
        self.phys_probe_mean = nn.Sequential(
            nn.Linear(belief_dim, 64), nn.SiLU(), nn.Linear(64, 2),
        )
        self.phys_probe_logvar = nn.Sequential(
            nn.Linear(belief_dim, 64), nn.SiLU(), nn.Linear(64, 2),
        )
    # 计算指尖位置
    def compute_public_tips(self, state_seq: torch.Tensor) -> list:
        st = state_seq.float()   # (B, T, state_dim)
        tips = []
        for idx_a, (s0, s1) in enumerate(self.tcp_slices):
            pos = st[..., s0:s1]    #  第 idx_a 只手的 TCP 位置 (B, T, 3)
            if self.tip_offset > 0.0 and self.quat_slices is not None and idx_a < len(self.quat_slices):
                q0, q1 = self.quat_slices[idx_a]
                quat = F.normalize(st[..., q0:q1], dim=-1, eps=1e-6)
                w, x, y, z = quat.unbind(dim=-1)
                ex = torch.stack([
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y + w * z),
                    2.0 * (x * z - w * y),
                ], dim=-1)
                tips.append(pos + self.tip_offset * ex)   # 沿 x 轴前推 0.155 m 得到指尖
            else:
                tips.append(pos)   #  ManiSkill：TCP 本身就在指尖
        return tips
    # 提取接触特征
    def _extract_contact_transitions(self, pc_seq: torch.Tensor, state_seq: torch.Tensor):
        xyz = pc_seq[..., :3].float()  # 点云坐标 (B, T, N, 3)，多余通道（颜色等）丢掉
        st = state_seq.float()         # (B, T, state_dim)
        q = st[..., :self.q_dim]       # 关节位置 (B, T, q_dim)
        dq = q[:, 1:] - q[:, :-1]      # 相邻帧差分，得到关节位移 (B, T-1, q_dim)
        vel = st[:, 1:, self.q_dim:2 * self.q_dim] if (st.shape[-1] >= 2 * self.q_dim and self.q_dim == 14) else dq
        ddq = vel - torch.cat([vel[:, :1], vel[:, :-1]], dim=1) # 加速度，动的顺不顺

        tips = self.compute_public_tips(st)
        dtips, slips, sags, densities, grips = [], [], [], [], []
        last_step_summary = []
        rad = 0.070 if self.tip_offset > 0.0 else 0.075
        dens_mult = 14.0 if self.tip_offset > 0.0 else 9.0
        for idx_a, tip in enumerate(tips):
            dtip = tip[:, 1:] - tip[:, :-1]
            dist2 = (xyz - tip.unsqueeze(2)).pow(2).sum(dim=-1)
            w = torch.exp(-dist2 / (rad ** 2))
            w_sum = w.sum(dim=-1, keepdim=True).clamp(min=1e-4)
            local_c = (w.unsqueeze(-1) * xyz).sum(dim=2) / w_sum
            d_obj = local_c[:, 1:] - local_c[:, :-1]
            dens = (w[:, 1:].mean(dim=-1, keepdim=True) * dens_mult).clamp(0.0, 2.0) # dens 是指尖附近的点密度，形状 (B, T-1, 1)。可以把它理解成"指尖是否贴着物体"的软指标
            if self.grip_slice is not None and st.shape[-1] >= self.grip_slice[1]:
                raw_g = st[:, 1:, self.grip_slice[0] + idx_a:self.grip_slice[0] + idx_a + 1]
                g_cl = (1.0 - raw_g).clamp(0.0, 1.0) if self.grip_in_01 else (0.5 * (1.0 - raw_g)).clamp(0.0, 1.0)
            else:
                g_cl = torch.ones_like(dens)
            drel = d_obj - dtip  # 物体局部和指尖的相对运动   物体被抓牢时，它跟着指尖一起动，drel 约为 0；一旦出现滑移，drel 就不为 0。这是推断质量和摩擦的核心信号。
            slip = drel * dens * (0.35 + 0.65 * g_cl) * 12.0   # slip 是滑移特征，按接触密度和夹爪闭合度加权：没碰到物体时接近 0，夹紧时权重最大。
            sag_z = drel[..., 2:3] * dens * 15.0   # sag_z 只取竖直分量，表示物体相对指尖往下坠，这和质量直接相关
            dtips.append(dtip * 8.0)
            slips.append(slip)
            sags.append(sag_z)
            densities.append(dens)
            grips.append(g_cl)
            last_step_summary.append(torch.cat([slip[:, -1], dens[:, -1]], dim=-1))

        feats = torch.cat([dq * 4.0, ddq * 2.0] + dtips + slips + sags + densities + grips, dim=-1).clamp(-6.0, 6.0)
        last_contact_vec = torch.cat(last_step_summary, dim=-1).clamp(-6.0, 6.0)
        max_last_dens = torch.cat([d[:, -1] for d in densities], dim=-1).amax(dim=-1)
        if self.q_dim == 14:
            ach_act = vel[:, -1] * 0.50
        else:
            # On ManiSkill3 (`action_dim=4`), achieved normalized TCP displacement + grip
            dtip_last = (tips[0][:, -1] - tips[0][:, -2]) / 0.065
            g_last = st[:, -1, 31:32] if st.shape[-1] >= 32 else torch.zeros_like(dtip_last[:, :1])
            ach_act = torch.cat([dtip_last, g_last], dim=-1).clamp(-1.5, 1.5)
        return feats, last_contact_vec, max_last_dens, ach_act

    def forward(self, pc_seq: torch.Tensor, state_seq: torch.Tensor,
                belief_carry: dict = None, f_cur: torch.Tensor = None,
                f_pred_prev: torch.Tensor = None, prev_cmd: torch.Tensor = None):
        B = pc_seq.shape[0]
        device = pc_seq.device
        trans_f, last_c_vec, max_dens, ach_act = self._extract_contact_transitions(pc_seq, state_seq)
        h = self.trans_net(trans_f)
        alpha = F.softplus(self.prec_gate(h)).clamp(max=3.5)
        obs_m = torch.tanh(self.obs_val(h)) * 2.0

        prec_win = alpha.sum(dim=1)
        eta_win = (alpha * obs_m).sum(dim=1)

        if belief_carry is not None and 'prec_accum' in belief_carry:
            prec_acc = 0.60 * belief_carry['prec_accum'].to(device) + 0.40 * prec_win
            eta_acc = 0.60 * belief_carry['eta_accum'].to(device) + 0.40 * eta_win
        else:
            prec_acc = prec_win
            eta_acc = eta_win

        if prev_cmd is None and belief_carry is not None and 'prev_cmd' in belief_carry:
            prev_cmd = belief_carry['prev_cmd'].to(device)
        if prev_cmd is not None and prev_cmd.shape == (B, self.action_dim):
            ach = ach_act[:, :self.action_dim] if ach_act.shape[-1] >= self.action_dim else prev_cmd
            ar_in = torch.cat([prev_cmd.float(), (ach.float() - prev_cmd.float()) * 4.0, last_c_vec], dim=-1).clamp(-6.0, 6.0)
            ar_h = self.act_resp_net(ar_in)
            c_w = ((max_dens - 0.14) / 0.48).clamp(0.0, 1.0).unsqueeze(-1)
            ar_a = c_w * 0.60 * F.softplus(self.act_resp_prec(ar_h)).clamp(max=3.2)
            ar_m = torch.tanh(self.act_resp_val(ar_h)) * 2.0
            prec_acc = prec_acc + ar_a
            eta_acc = eta_acc + ar_a * ar_m

        if f_cur is not None and f_pred_prev is not None and f_cur.shape == f_pred_prev.shape:
            diff_f = f_cur.float() - f_pred_prev.to(device).float()
            fc_m = f_cur.float().mean(dim=1)
            slot_err = (diff_f.norm(dim=-1) * 0.35).clamp(0.0, 4.0)
            ih = self.innov_net(torch.cat([fc_m, diff_f.mean(dim=1), slot_err], dim=-1))
            ia = 0.55 * F.softplus(self.innov_prec(ih)).clamp(max=3.5)
            im = torch.tanh(self.innov_val(ih)) * 2.0
            prec_acc = prec_acc + ia
            eta_acc = eta_acc + ia * im

        prec_t = 1.0 + prec_acc
        mu_psi = eta_acc / prec_t
        sigma_psi = prec_t.rsqrt()
        next_carry = {'prec_accum': prec_acc.detach(), 'eta_accum': eta_acc.detach()}
        return mu_psi, sigma_psi, prec_t, next_carry

    def physics_grounding_loss(self, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                               phys_params: torch.Tensor) -> torch.Tensor:
        t_mass = torch.log(phys_params[:, 0].clamp(min=0.2))
        t_mu = phys_params[:, 1] - 0.70
        target = torch.stack([t_mass, t_mu], dim=-1)
        pred_m = self.phys_probe_mean(mu_psi)
        pred_lv = self.phys_probe_logvar(mu_psi).clamp(-4.0, 2.0)
        eff_var = torch.exp(pred_lv) + 0.25 * sigma_psi.mean(dim=-1, keepdim=True).pow(2)
        return (0.5 * ((target - pred_m).pow(2) / eff_var + torch.log(eff_var))).mean()


class CFPIWorldDecisionModel(nn.Module):
    """Dual-Subspace Counterfactual Decision & Privileged-Regret World Model (`u_out _|_ u_info`).

    Learns:
      - Multi-horizon slot futures `f_jepa`, physical grounding `f_phys`, `u_out _|_ u_info`
      - Optimal outcome anchor `(u*, V*)` and `Q_open(k in {2,3,4})` ensemble
      - 4-way causal decomposition payoffs `(dV_resamp, dV_obs, dV_mech, dV_causal_info, r_switch)`
      - Privileged Physics-Bifurcation Regret `regret_psi` & Alignment Perturbation Cost `align_cost`
        for Raiffa Regret-Uncertainty Active Probing (`VoI_CFPI`)!
    """

    def __init__(self, dim: int = 384, num_slots: int = 10, action_dim: int = 14,
                 horizon: int = 16, num_horizons: int = 4, fut_dim: int = 64,
                 dec_dim: int = 32, belief_dim: int = 16, phys_dim: int = 24,
                 num_tasks: int = 8, ensemble_size: int = 5):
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

        # 1. Task-Outcome Quotient Subspace `u_out`
        self.dec_task_emb = nn.Embedding(num_tasks, 128)
        self.out_slot_proj = nn.Sequential(nn.Linear(fut_dim, 128), nn.LayerNorm(128), nn.GELU())
        self.out_queries = nn.Parameter(torch.randn(1, num_horizons, 128) * 0.02)
        self.out_attn_w = nn.Linear(128, 128)
        self.out_proj = nn.Sequential(
            nn.Linear(256 + 2 * belief_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, dec_dim),
        )

        # 2. Orthogonal Interactive-Information Subspace `u_info` (`u_out _|_ u_info`)
        self.info_act_proj = nn.Sequential(nn.Linear(horizon * action_dim, 128), nn.LayerNorm(128), nn.GELU())
        self.info_slot_proj = nn.Sequential(nn.Linear(2 * fut_dim, 128), nn.LayerNorm(128), nn.GELU())
        self.info_queries = nn.Parameter(torch.randn(1, num_horizons, 128) * 0.02)
        self.info_attn_w = nn.Linear(128, 128)
        self.info_proj = nn.Sequential(
            nn.Linear(256 + 128 + 2 * belief_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, dec_dim),
        )

        # 3. Optimal Anchor `(u*, V*)`
        self.star_queries = nn.Parameter(torch.randn(1, num_horizons, dim) * 0.02)
        s_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 2, dropout=0.05,
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.star_net = nn.TransformerEncoder(s_layer, num_layers=2)
        self.star_norm = nn.LayerNorm(dim)
        self.star_u_head = nn.Linear(dim, dec_dim)
        self.star_v_head = nn.Sequential(nn.Linear(dim + 2 * belief_dim, 128), nn.GELU(), nn.Linear(128, 1))

        # 4. Open-loop value ensemble `Q_open(k in {2,3,4})` + `[once_logit, prog_pred]`
        self.delta_slot_enc = nn.Sequential(
            nn.Linear(fut_dim * 2, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 128),
        )
        q_in = dim + 2 * belief_dim + num_horizons * (256 + dec_dim)
        self.q_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(q_in, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.10),
                nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 5),
            )
            for _ in range(ensemble_size)
        ])

        # 5. Decoupled Counterfactual Horizon, Causal Probe VoI, & Privileged-Regret/Alignment Heads
        cf_in = dim + 2 * belief_dim + num_horizons * (2 * dec_dim)
        self.horizon_payoff_head = nn.Sequential(
            nn.Linear(cf_in, 192), nn.LayerNorm(192), nn.GELU(),
            nn.Linear(192, 96), nn.GELU(), nn.Linear(96, 3),  # [dV_resamp, dV_obs, R_switch]
        )
        prb_in = dim + 2 * belief_dim + num_horizons * dec_dim
        self.probe_voi_head = nn.Sequential(
            nn.Linear(prb_in, 160), nn.LayerNorm(160), nn.GELU(),
            nn.Linear(160, 80), nn.GELU(), nn.Linear(80, 3),  # [dV_mech, dV_causal_info, probe_slip_pred]
        )
        # Regret & Alignment Sensitivity Head:
        # `regret_psi` reads `(z_m, task_emb, u_info)` -> true sensitivity of optimal action to hidden physics
        # `align_cost` reads `(z_m, task_emb, u_out)`  -> millimeter geometric precision penalty (e.g. `stamp_seal`, late place)
        self.regret_head = nn.Sequential(
            nn.Linear(dim + 128 + num_horizons * dec_dim, 160), nn.LayerNorm(160), nn.GELU(),
            nn.Linear(160, 1),
        )
        self.align_cost_head = nn.Sequential(
            nn.Linear(dim + 128 + num_horizons * dec_dim, 160), nn.LayerNorm(160), nn.GELU(),
            nn.Linear(160, 1),
        )
        self.info_prec_head = nn.Sequential(
            nn.Linear(prb_in, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 4 * belief_dim),
        )
        self.fb_summary_proj = nn.Sequential(
            nn.Linear(num_horizons * (2 * dec_dim) + 13, dim // 2),
            nn.LayerNorm(dim // 2), nn.SiLU(),
        )
        # JEPA Counterfactual Failure-to-Recovery Regime Head: predicts whether base flow `a_cand`
        # is trapped in a post-drop failure basin requiring clock-deconfounded counterfactual recovery flow
        self.cf_regime_head = nn.Sequential(
            nn.Linear(dim + 128 + num_horizons * dec_dim + 7, 160),
            nn.LayerNorm(160), nn.GELU(),
            nn.Linear(160, 64), nn.GELU(),
            nn.Linear(64, 1),
        )

    def predict_cf_regime_logit(self, z_slots: torch.Tensor, task_id: torch.Tensor,
                                u_star: torch.Tensor, u_out: torch.Tensor,
                                q_lcb: torch.Tensor, v_logit: torch.Tensor,
                                st_cur: torch.Tensor) -> torch.Tensor:
        B = z_slots.shape[0]
        z_m = z_slots.float().mean(dim=1)
        t_dec = self.dec_task_emb(task_id)
        r_out = (u_star.float() - u_out.float()).reshape(B, -1)
        v_s = torch.sigmoid(v_logit.float())
        cf_v_gap = (v_s - q_lcb.float().mean(dim=-1)).unsqueeze(-1)
        cf_u_gap = (u_star.float() - u_out.float()).norm(dim=-1).mean(dim=-1, keepdim=True) * 0.25
        if st_cur.shape[-1] >= 38:
            tcp_sep = ((st_cur.float()[:, 28:31] - st_cur.float()[:, 35:38]).norm(dim=-1, keepdim=True) - 0.23).clamp(-0.30, 0.50)
        else:
            tcp_sep = torch.zeros((B, 1), device=z_slots.device, dtype=torch.float32)
        g_feats = torch.cat([cf_v_gap, cf_u_gap, tcp_sep], dim=-1)
        feat = torch.cat([z_m, t_dec, r_out, q_lcb.float(), v_s.unsqueeze(-1), g_feats], dim=-1)
        return self.cf_regime_head(feat).squeeze(-1)

    def extract_u_out(self, fut_repr: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                      task_id: torch.Tensor) -> torch.Tensor:
        B = fut_repr.shape[0]
        t_emb = self.dec_task_emb(task_id)
        b_cat = torch.cat([mu_psi, sigma_psi], dim=-1).unsqueeze(1).expand(-1, self.num_horizons, -1)
        f_h = fut_repr.reshape(B, self.num_horizons, self.num_slots, self.fut_dim)
        s_feat = self.out_slot_proj(f_h)
        q = self.out_queries.expand(B, -1, -1) + t_emb.unsqueeze(1)
        k = self.out_attn_w(s_feat)
        attn = torch.softmax((k * q.unsqueeze(2)).sum(dim=-1) / math.sqrt(128.0), dim=-1)
        p_attn = (attn.unsqueeze(-1) * s_feat).sum(dim=2)
        p_max = s_feat.max(dim=2).values
        raw = self.out_proj(torch.cat([p_attn, p_max, b_cat], dim=-1))
        return F.normalize(raw, dim=-1) * self.dec_scale

    def extract_u_info(self, fut_repr: torch.Tensor, cur_repr: torch.Tensor, act_chunk: torch.Tensor,
                       mu_psi: torch.Tensor, sigma_psi: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        B = fut_repr.shape[0]
        t_emb = self.dec_task_emb(task_id)
        b_cat = torch.cat([mu_psi, sigma_psi], dim=-1).unsqueeze(1).expand(-1, self.num_horizons, -1)
        a_feat = self.info_act_proj(act_chunk.reshape(B, -1)).unsqueeze(1).expand(-1, self.num_horizons, -1)
        f_h = fut_repr.reshape(B, self.num_horizons, self.num_slots, self.fut_dim)
        cur_e = cur_repr.unsqueeze(1).expand(-1, self.num_horizons, -1, -1)
        s_feat = self.info_slot_proj(torch.cat([f_h, f_h - cur_e], dim=-1))
        q = self.info_queries.expand(B, -1, -1) + t_emb.unsqueeze(1) + 0.5 * a_feat
        k = self.info_attn_w(s_feat)
        attn = torch.softmax((k * q.unsqueeze(2)).sum(dim=-1) / math.sqrt(128.0), dim=-1)
        p_attn = (attn.unsqueeze(-1) * s_feat).sum(dim=2)
        p_max = s_feat.max(dim=2).values
        raw = self.info_proj(torch.cat([p_attn, p_max, a_feat, b_cat], dim=-1))
        return F.normalize(raw, dim=-1) * self.dec_scale

    def predict(self, z_slots: torch.Tensor, cur_repr: torch.Tensor,
                mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                act_chunk: torch.Tensor, task_id: torch.Tensor, dt_stride: torch.Tensor):
        B = z_slots.shape[0]
        b_tok = self.belief_proj(torch.cat([mu_psi, sigma_psi], dim=-1)).unsqueeze(1)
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
        u_out = self.extract_u_out(f_jepa, mu_psi, sigma_psi, task_id)
        u_info = self.extract_u_info(f_jepa, cur_repr, act_chunk, mu_psi, sigma_psi, task_id)
        return f_jepa, f_phys, u_out, u_info

    def optimal_anchor(self, z_slots: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                       task_id: torch.Tensor, dt_stride: torch.Tensor):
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

    def evaluate_decision_quantities(self, z_slots: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                                     fut_repr: torch.Tensor, cur_repr: torch.Tensor,
                                     u_out: torch.Tensor, u_info: torch.Tensor, task_id: torch.Tensor,
                                     *, uncapped_voi: bool = False):
        B = z_slots.shape[0]
        z_m = z_slots.mean(dim=1)
        b_raw = torch.cat([mu_psi, sigma_psi], dim=-1)
        uo_flat = u_out.reshape(B, -1)
        ui_flat = u_info.reshape(B, -1)
        t_dec = self.dec_task_emb(task_id)

        f_h = fut_repr.reshape(B, self.num_horizons, self.num_slots, self.fut_dim)
        cur_e = cur_repr.unsqueeze(1).expand(-1, self.num_horizons, -1, -1)
        s_feat = self.delta_slot_enc(torch.cat([f_h, f_h - cur_e], dim=-1))
        pooled = torch.cat([s_feat.mean(dim=2), s_feat.max(dim=2).values], dim=-1).reshape(B, -1)
        q_feat = torch.cat([z_m, b_raw, pooled, uo_flat], dim=-1)
        q_ens = torch.stack([h(q_feat) for h in self.q_heads], dim=1)

        cf_raw = self.horizon_payoff_head(torch.cat([z_m, b_raw, uo_flat, ui_flat], dim=-1))
        dv_resamp = 0.45 * torch.tanh(cf_raw[:, 0])
        dv_obs = 0.45 * torch.tanh(cf_raw[:, 1])
        r_switch = F.softplus(cf_raw[:, 2] - 1.2).clamp(max=0.45)

        prb_in = torch.cat([z_m, b_raw, ui_flat], dim=-1)
        prb_raw = self.probe_voi_head(prb_in)
        dv_mech = 0.40 * torch.tanh(prb_raw[:, 0])
        dv_causal_info = 0.40 * torch.tanh(prb_raw[:, 1])
        probe_slip_pred = F.softplus(prb_raw[:, 2] - 1.5)

        regret_psi = 0.45 * torch.sigmoid(self.regret_head(torch.cat([z_m, t_dec, ui_flat], dim=-1)).squeeze(-1))
        align_cost = 0.45 * torch.sigmoid(self.align_cost_head(torch.cat([z_m, t_dec, uo_flat], dim=-1)).squeeze(-1))

        # Multiplicative Raiffa Regret-Uncertainty VoI minus Geometric Alignment Risk!
        # Automatically suppresses probing when `regret_psi ~ 0` or `align_cost` is high (`stamp_seal`, late placement!)
        sigma_m = sigma_psi.mean(dim=-1)
        psi_unc = (0.25 + 0.75 * sigma_m).clamp(0.25, 1.0)
        regret_voi = 0.85 * regret_psi * (sigma_m - 0.55).clamp(min=0.0)
        eff_dv_mech = dv_mech if uncapped_voi else dv_mech.clamp(min=-0.010)
        dv_probe = (
            eff_dv_mech
            + psi_unc * dv_causal_info.clamp(min=0.0)
            + regret_voi
            - 0.80 * (align_cost - 0.08).clamp(min=0.0)
        )
        delta_prec = F.softplus(self.info_prec_head(prb_in)).reshape(B, 4, self.belief_dim).clamp(max=4.0)

        return {
            'q_ens': q_ens,
            'dv_resamp': dv_resamp,
            'dv_obs': dv_obs,
            'dv_probe': dv_probe,
            'dv_mech': dv_mech,
            'dv_causal_info': dv_causal_info,
            'regret_psi': regret_psi,
            'align_cost': align_cost,
            'r_switch': r_switch,
            'probe_slip_pred': probe_slip_pred,
            'delta_prec': delta_prec,
        }

    def compute_replan_cost(self, mu_psi: torch.Tensor, belief_filter: nn.Module,
                            act_cand: torch.Tensor, qdot_prev: torch.Tensor,
                            r_switch: torch.Tensor, align_cost: torch.Tensor,
                            k_mode: torch.Tensor, arm_mask: torch.Tensor,
                            base_switch_cost: float = 0.005, contact_gate: torch.Tensor = None,
                            q_mean: torch.Tensor = None, q_std: torch.Tensor = None,
                            v_star: torch.Tensor = None) -> torch.Tensor:
        """Precision- & Slip-Aware Bidirectional Horizon Cost:
        - High `align_cost` (`stamp_seal`, pre-release `StackCube`/`place_shoe`) penalizes long open-loop `k >= 3` -> crisp `k=2`!
        - Post-probe identified low friction (`low_mu_ex > 0`) during mid-transport locks onto smooth `k=3`!
        """
        phys_est = belief_filter.phys_probe_mean(mu_psi)
        low_mu_prob = torch.sigmoid(-3.5 * (phys_est[:, 1] + 0.22))
        low_mu_ex = (low_mu_prob - 0.36).clamp(min=0.0)
        c_g = contact_gate.float() if contact_gate is not None else torch.zeros_like(low_mu_prob)

        am2 = arm_mask.view(1, -1)
        am3 = arm_mask.view(1, 1, -1)
        grip_w = (1.0 - am3).clamp(min=0.0)
        grip_sw = ((act_cand[:, 1:4] - act_cand[:, 0:1]).abs() * grip_w).amax(dim=(1, 2))
        curv = (((act_cand[:, 3] - act_cand[:, 0]) * am2).pow(2).mean(dim=-1) + 1e-8).sqrt()
        vel_jump = (((act_cand[:, 0] - qdot_prev) * am2).pow(2).mean(dim=-1) + 1e-8).sqrt()
        jerk_init = (((act_cand[:, 1:3] - act_cand[:, 0:2]) * am3).pow(2).mean(dim=(1, 2)) + 1e-8).sqrt()
        act_mag = (((act_cand[:, :3] * am3).pow(2).mean(dim=(1, 2)) + 1e-8).sqrt())
        act_peak = (act_cand[:, :4] * am3).abs().amax(dim=(1, 2))

        hi_align = (align_cost - 0.14).clamp(min=0.0)
        not_releasing = ((grip_sw < 0.20) & (align_cost < 0.20)).to(low_mu_ex.dtype)
        eff_slip = low_mu_ex * c_g * not_releasing

        unc_relief = torch.zeros_like(low_mu_prob)
        if q_mean is not None and v_star is not None and q_std is not None:
            subopt = (v_star - q_mean.max(dim=-1).values).clamp(min=0.0) + 2.2 * q_std.mean(dim=-1)
            unc_relief = 0.024 * (1.0 - eff_slip) * (subopt - 0.05).clamp(min=0.0)

        k_idx = (k_mode - 2).clamp(0, 2)
        freq_w = torch.tensor([1.0, 0.333, 0.0], device=mu_psi.device, dtype=mu_psi.dtype)[k_idx]
        raw_cost = (
            base_switch_cost
            + 0.75 * eff_slip * (r_switch + 0.14 * vel_jump + 0.08 * jerk_init)
            - 0.016 * grip_sw
            - 0.024 * hi_align
            - 0.010 * (1.0 - eff_slip) * (curv - 0.14).clamp(min=0.0)
            - unc_relief
        ).clamp(0.0, 0.18)

        k4_slip_cap = 0.038 * eff_slip * (k_mode == 4).to(low_mu_ex.dtype)
        align_open_risk = 0.042 * hi_align * (k_mode.float() - 2.0).clamp(min=0.0)
        comp_risk = (k_mode.float() - 2.0).clamp(min=0.0) * (
            (1.0 - 0.55 * eff_slip) * (
                0.042 * (act_mag - 0.085).clamp(min=0.0)
                + 0.120 * (act_peak - 0.54).clamp(min=0.0)
            )
            + 0.065 * (grip_sw - 0.20).clamp(min=0.0)
        ) + k4_slip_cap + align_open_risk
        return freq_w * raw_cost + comp_risk

    def _compute_telescoped_mode_utility(
        self, q_lcb: torch.Tensor, dv_resamp: torch.Tensor, dv_obs: torch.Tensor,
        dv_probe: torch.Tensor, align_cost: torch.Tensor, c_rep: torch.Tensor,
        k_mode: torch.Tensor, probe_flag: torch.Tensor, probe_elig: torch.Tensor = None,
    ) -> torch.Tensor:
        k_idx = (k_mode - 2).clamp(0, 2)
        q_k = q_lcb.gather(1, k_idx.unsqueeze(1)).squeeze(1)
        ben_w = torch.tensor([1.0, 0.68, 0.0], device=q_lcb.device, dtype=q_lcb.dtype)[k_idx]
        q_tele = q_lcb[:, 2] + ben_w * (dv_resamp + dv_obs)
        p_f = probe_flag.float()
        pe = probe_elig.float() if probe_elig is not None else torch.ones_like(dv_probe)
        u_base = 0.55 * q_k + 0.45 * q_tele - (1.0 - 0.75 * p_f) * c_rep
        # Probing is strictly vetoed whenever `align_cost >= 0.22` (`stamp_seal` or final millimeter placement!)
        can_probe = (pe > 0.20) & (align_cost < 0.22) & (dv_probe > 0.015)
        phi_prb = torch.where(can_probe, 1.35 * dv_probe, torch.full_like(dv_probe, -0.50))
        return u_base + p_f * phi_prb

    def build_fb_summary(self, u_star: torch.Tensor, u_out: torch.Tensor, u_info: torch.Tensor,
                         q_lcb: torch.Tensor, dq: dict, delta_cf: torch.Tensor, q_std: torch.Tensor) -> torch.Tensor:
        B = u_out.shape[0]
        r_out = (u_star - u_out).reshape(B, -1)
        ui_f = u_info.reshape(B, -1)
        scalars = torch.cat([
            delta_cf.unsqueeze(-1),
            q_lcb,
            dq['dv_resamp'].unsqueeze(-1),
            dq['dv_obs'].unsqueeze(-1),
            dq['dv_probe'].unsqueeze(-1),
            dq['dv_causal_info'].unsqueeze(-1),
            dq['regret_psi'].unsqueeze(-1),
            dq['align_cost'].unsqueeze(-1),
            dq['r_switch'].unsqueeze(-1),
            q_std.mean(dim=-1, keepdim=True),
            (u_star - u_out).norm(dim=-1).mean(dim=-1, keepdim=True) * 0.5,
        ], dim=-1)
        return self.fb_summary_proj(torch.cat([r_out, ui_f, scalars], dim=-1))

    def compute_vanishing_guidance(
        self, z_slots: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
        cur_repr: torch.Tensor, belief_filter: nn.Module,
        x_act: torch.Tensor, v_pred: torch.Tensor, tau_t: torch.Tensor,
        task_id: torch.Tensor, dt_stride: torch.Tensor,
        k_mode: torch.Tensor, probe_flag: torch.Tensor, qdot_prev: torch.Tensor, arm_mask: torch.Tensor,
        *, contact_gate: torch.Tensor = None, probe_elig: torch.Tensor = None,
        u_star: torch.Tensor = None, v_logit: torch.Tensor = None, f_innov: torch.Tensor = None,
        lcb_beta: float = 0.30, margin_v: float = 0.024, margin_cos: float = 0.018,
        base_switch_cost: float = 0.020, uncapped_voi: bool = False,
    ):
        B = z_slots.shape[0]
        zf, mf, sf, cf = z_slots.detach().float(), mu_psi.detach().float(), sigma_psi.detach().float(), cur_repr.detach().float()
        dtf, qdf, amf = dt_stride.detach().float(), qdot_prev.detach().float(), arm_mask.detach().float()

        with torch.no_grad():
            if u_star is None or v_logit is None:
                u_star, v_logit = self.optimal_anchor(zf, mf, sf, task_id, dtf)
            else:
                u_star, v_logit = u_star.detach().float(), v_logit.detach().float()

        with torch.enable_grad():
            x_in = x_act.detach().float().requires_grad_(True)
            tau_v = tau_t.detach().float().view(B, 1, 1) if torch.is_tensor(tau_t) else float(tau_t)
            a0_raw = x_in + tau_v * v_pred.detach().float()
            a0_cl = a0_raw.clamp(-1.0, 1.0)
            a0 = a0_cl + 0.15 * (a0_raw - a0_cl)

            f_jepa, _, _, u_info = self.predict(zf, cf, mf, sf, a0, task_id, dtf)
            if f_innov is not None:
                kappa = (0.32 + 0.30 * sf.mean(dim=-1)).clamp(0.32, 0.56)
                f_raw_c = f_jepa.reshape(B, self.num_horizons, self.num_slots, self.fut_dim) + \
                          kappa.view(B, 1, 1, 1) * f_innov.detach().float().unsqueeze(1)
                realized = (F.normalize(f_raw_c, dim=-1) * self.fut_scale).reshape(B, -1, self.fut_dim)
            else:
                realized = f_jepa

            u_out = self.extract_u_out(realized, mf, sf, task_id)
            dq = self.evaluate_decision_quantities(zf, mf, sf, realized, cf, u_out, u_info, task_id, uncapped_voi=uncapped_voi)
            q_probs = torch.sigmoid(dq['q_ens'][..., :3])
            q_mean = q_probs.mean(dim=1)
            q_std = q_probs.std(dim=1, unbiased=False)
            q_lcb = q_mean - lcb_beta * q_std

            v_star_ng = torch.sigmoid(v_logit)
            c_rep = self.compute_replan_cost(
                mf, belief_filter, a0, qdf, dq['r_switch'], dq['align_cost'].detach(),
                k_mode, amf, base_switch_cost=base_switch_cost, contact_gate=contact_gate,
                q_mean=q_mean.detach(), q_std=q_std.detach(), v_star=v_star_ng,
            )
            p_gate = probe_elig.float() if probe_elig is not None else torch.ones_like(dq['dv_probe'])
            eff_dv_probe = dq['dv_probe'] * p_gate
            u_mode = self._compute_telescoped_mode_utility(
                q_lcb, dq['dv_resamp'], dq['dv_obs'], eff_dv_probe, dq['align_cost'],
                c_rep, k_mode, probe_flag, probe_elig=p_gate,
            )
            p_f = probe_flag.float()
            k_idx = (k_mode - 2).clamp(0, 2)
            q_k = q_lcb.gather(1, k_idx.unsqueeze(1)).squeeze(1)
            ben_w = torch.tensor([1.0, 0.68, 0.0], device=zf.device, dtype=q_lcb.dtype)[k_idx]
            u_traj = 0.55 * q_k + 0.45 * (q_lcb[:, 2] + ben_w * (dq['dv_resamp'] + dq['dv_obs'])) + p_f * eff_dv_probe - c_rep

            smooth_p = (a0[:, 1:] - a0[:, :-1]).pow(2).mean(dim=(1, 2))
            e_tcd = (1.00 * (u_out - u_star).pow(2).mean(dim=(1, 2)) - 0.50 * u_traj + 0.008 * smooth_p).sum()
            grad_e = torch.autograd.grad(e_tcd, x_in)[0]

        with torch.no_grad():
            g_raw = -grad_e
            v_star = torch.sigmoid(v_logit)
            q_k_mean = q_mean.detach().gather(1, k_idx.unsqueeze(1)).squeeze(1)
            d_cos = (1.0 - F.cosine_similarity(u_star, u_out.detach(), dim=-1)).mean(dim=-1)
            gap_v = huber_hinge(v_star - q_k_mean, margin=margin_v, delta=0.025)
            gap_u = huber_hinge(d_cos, margin=margin_cos, delta=0.025)
            gap_unc = huber_hinge(q_std.detach().mean(dim=-1), margin=0.032, delta=0.020)
            gap_prb = p_f * huber_hinge(eff_dv_probe.detach(), margin=0.010, delta=0.025)
            delta_cf = gap_v + 0.85 * gap_u + 0.65 * gap_unc + 0.45 * gap_prb
            dq_det = {k: v.detach() for k, v in dq.items()}
            fb_sum = self.build_fb_summary(u_star, u_out.detach(), u_info.detach(), q_lcb.detach(), dq_det, delta_cf, q_std.detach())
            return {
                'a0': a0_cl.detach(),
                'g_raw': g_raw,
                'delta_cf': delta_cf,
                'u_mode': u_mode.detach(),
                'q_lcb': q_lcb.detach(),
                'fb_sum': fb_sum,
                **dq_det,
            }

    @torch.no_grad()
    def evaluate_modes_nograd(
        self, z_slots: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
        cur_repr: torch.Tensor, belief_filter: nn.Module,
        act_cands: torch.Tensor, task_id: torch.Tensor, dt_stride: torch.Tensor,
        k_mode: torch.Tensor, probe_flag: torch.Tensor, qdot_prev: torch.Tensor, arm_mask: torch.Tensor,
        *, contact_gate: torch.Tensor = None, probe_elig: torch.Tensor = None,
        u_star: torch.Tensor = None, v_logit: torch.Tensor = None, f_innov: torch.Tensor = None,
        lcb_beta: float = 0.30, margin_v: float = 0.024, margin_cos: float = 0.018,
        base_switch_cost: float = 0.020, uncapped_voi: bool = False,
    ):
        B = z_slots.shape[0]
        zf, mf, sf, cf, dtf = z_slots.float(), mu_psi.float(), sigma_psi.float(), cur_repr.float(), dt_stride.float()
        if u_star is None or v_logit is None:
            u_star, v_logit = self.optimal_anchor(zf, mf, sf, task_id, dtf)

        f_jepa, _, _, u_info = self.predict(zf, cf, mf, sf, act_cands.float(), task_id, dtf)
        if f_innov is not None:
            kappa = (0.32 + 0.30 * sf.mean(dim=-1)).clamp(0.32, 0.56)
            f_raw_c = f_jepa.reshape(B, self.num_horizons, self.num_slots, self.fut_dim) + \
                      kappa.view(B, 1, 1, 1) * f_innov.float().unsqueeze(1)
            realized = (F.normalize(f_raw_c, dim=-1) * self.fut_scale).reshape(B, -1, self.fut_dim)
        else:
            realized = f_jepa

        u_out = self.extract_u_out(realized, mf, sf, task_id)
        dq = self.evaluate_decision_quantities(zf, mf, sf, realized, cf, u_out, u_info, task_id, uncapped_voi=uncapped_voi)
        q_probs = torch.sigmoid(dq['q_ens'][..., :3])
        q_mean = q_probs.mean(dim=1)
        q_std = q_probs.std(dim=1, unbiased=False)
        q_lcb = q_mean - lcb_beta * q_std

        v_star = torch.sigmoid(v_logit)
        k_idx = (k_mode - 2).clamp(0, 2)
        q_k_mean = q_mean.gather(1, k_idx.unsqueeze(1)).squeeze(1)
        p_f = probe_flag.float()
        c_rep = self.compute_replan_cost(
            mf, belief_filter, act_cands.float(), qdot_prev.float(), dq['r_switch'], dq['align_cost'],
            k_mode, arm_mask.float(), base_switch_cost=base_switch_cost, contact_gate=contact_gate,
            q_mean=q_mean, q_std=q_std, v_star=v_star,
        )
        p_gate = probe_elig.float() if probe_elig is not None else torch.ones_like(dq['dv_probe'])
        eff_dv_probe = dq['dv_probe'] * p_gate
        u_mode = self._compute_telescoped_mode_utility(
            q_lcb, dq['dv_resamp'], dq['dv_obs'], eff_dv_probe, dq['align_cost'],
            c_rep, k_mode, probe_flag, probe_elig=p_gate,
        )

        d_cos = (1.0 - F.cosine_similarity(u_star, u_out, dim=-1)).mean(dim=-1)
        gap_v = huber_hinge(v_star - q_k_mean, margin=margin_v, delta=0.025)
        gap_u = huber_hinge(d_cos, margin=margin_cos, delta=0.025)
        gap_unc = huber_hinge(q_std.mean(dim=-1), margin=0.032, delta=0.020)
        gap_prb = p_f * huber_hinge(eff_dv_probe, margin=0.010, delta=0.025)
        delta_cf = gap_v + 0.85 * gap_u + 0.65 * gap_unc + 0.45 * gap_prb
        fb_sum = self.build_fb_summary(u_star, u_out, u_info, q_lcb, dq, delta_cf, q_std)
        return {
            'u_mode': u_mode,
            'delta_cf': delta_cf,
            'q_lcb': q_lcb,
            'c_replan': c_rep,
            'fb_sum': fb_sum,
            'f_jepa': f_jepa,
            'u_out': u_out,
            'u_info': u_info,
            **dq,
        }


class CFPIPolicyImproverAdapter(nn.Module):
    """2-Block Full-Mode Residual Policy-Improving Flow Adapter (`dv_CFPI`).

    Active across ALL `(k in {2,3,4}, probe in {0,1})` modes (curing `TCD-CI`'s `k=2` zero-gate blindness!),
    conditioned on `(z_pol, mu_psi, sigma_psi, phys_hat, f_innov, k_mode, probe_flag, qdot_prev)`.
    """

    def __init__(self, dim: int, action_dim: int, horizon: int, belief_dim: int = 16, fut_dim: int = 64):
        super().__init__()
        h_dim = (dim * 3) // 4
        h_dim = (h_dim // 8) * 8  # divisible by 8 heads (288 for dim=384, 240 for dim=320)
        self.h_dim = h_dim

        self.act_proj = nn.Linear(action_dim, h_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, horizon, h_dim) * 0.02)
        self.k_emb = nn.Embedding(5, h_dim)
        self.probe_emb = nn.Embedding(2, h_dim)
        self.tau_proj = nn.Sequential(nn.Linear(h_dim, h_dim), nn.SiLU(), nn.Linear(h_dim, h_dim))
        # Context includes `z_mean(dim) + mu_psi(16) + sigma_psi(16) + phys_hat(2) + qdot_prev(action_dim)`
        self.ctx_proj = nn.Sequential(
            nn.Linear(dim + 2 * belief_dim + 2 + action_dim, h_dim),
            nn.LayerNorm(h_dim), nn.SiLU(), nn.Linear(h_dim, h_dim),
        )
        self.contact_proj = nn.Sequential(
            nn.Linear(2, h_dim // 2), nn.SiLU(), nn.Linear(h_dim // 2, h_dim),
        )
        self.innov_proj = nn.Sequential(nn.LayerNorm(fut_dim), nn.Linear(fut_dim, h_dim))
        nn.init.zeros_(self.innov_proj[-1].weight)
        nn.init.zeros_(self.innov_proj[-1].bias)
        self.z_kv = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, h_dim))

        # Two residual Temporal-SelfAttn + Observation-CrossAttn + SwiGLU blocks
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                'n_sa': nn.LayerNorm(h_dim),
                'sa': nn.MultiheadAttention(h_dim, 8 if h_dim % 8 == 0 else 4, dropout=0.04, batch_first=True),
                'n_ca': nn.LayerNorm(h_dim),
                'ca': nn.MultiheadAttention(h_dim, 8 if h_dim % 8 == 0 else 4, dropout=0.04, batch_first=True),
                'n_ff': nn.LayerNorm(h_dim),
                'ff': SwiGLU(h_dim, h_dim * 2, dropout=0.04),
            })
            for _ in range(2)
        ])

        self.out_proj = nn.Sequential(nn.LayerNorm(h_dim), nn.Linear(h_dim, action_dim))
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)
        self.res_scale = nn.Parameter(torch.tensor(0.90))

    def forward(self, x_act: torch.Tensor, tau: torch.Tensor, z_ctx: torch.Tensor,
                mu_psi: torch.Tensor, sigma_psi: torch.Tensor, phys_hat: torch.Tensor,
                k_mode: torch.Tensor, probe_flag: torch.Tensor, qdot_prev: torch.Tensor,
                f_innov: torch.Tensor = None, contact_cue: torch.Tensor = None) -> torch.Tensor:
        t_emb = self.tau_proj(sinusoidal_embedding(tau * 100.0, self.h_dim))
        c_in = torch.cat([z_ctx.mean(dim=1), mu_psi, sigma_psi, phys_hat.to(x_act.dtype), qdot_prev], dim=-1)
        cond = t_emb + self.ctx_proj(c_in) + self.k_emb(k_mode.clamp(1, 4)) + self.probe_emb(probe_flag.clamp(0, 1))
        if contact_cue is not None:
            cond = cond + self.contact_proj(contact_cue.to(x_act.dtype))
        if f_innov is not None:
            inn_gate = (f_innov.float().norm(dim=-1).mean(dim=-1, keepdim=True) / 0.04).clamp(0.0, 1.0).to(x_act.dtype)
            cond = cond + inn_gate * self.innov_proj(f_innov.mean(dim=1).to(x_act.dtype))

        h = self.act_proj(x_act) + self.pos_emb[:, :x_act.shape[1]] + cond.unsqueeze(1)
        zk = self.z_kv(z_ctx)
        for blk in self.blocks:
            q_sa = blk['n_sa'](h)
            h = h + blk['sa'](q_sa, q_sa, q_sa, need_weights=False)[0]
            h = h + blk['ca'](blk['n_ca'](h), zk, zk, need_weights=False)[0]
            h = h + blk['ff'](blk['n_ff'](h))
        return 1.25 * torch.tanh(self.res_scale) * self.out_proj(h)


class CFPIAmortizedVelHead(nn.Module):
    """Zero-Grad Mid-Flow Lookahead Refinement Head (`CFPI-Distill`)."""

    def __init__(self, dim: int, action_dim: int, horizon: int, belief_dim: int = 16):
        super().__init__()
        h_dim = dim // 2
        self.in_proj = nn.Linear(2 * action_dim, h_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, horizon, h_dim) * 0.02)
        self.k_emb = nn.Embedding(5, h_dim)
        self.probe_emb = nn.Embedding(2, h_dim)
        self.tau_proj = nn.Sequential(nn.Linear(h_dim, h_dim), nn.SiLU(), nn.Linear(h_dim, h_dim))
        self.ctx_proj = nn.Sequential(
            nn.Linear(dim + 2 * belief_dim + h_dim + action_dim, h_dim),
            nn.LayerNorm(h_dim), nn.SiLU(), nn.Linear(h_dim, h_dim),
        )
        self.conv_blk = nn.Sequential(
            nn.Conv1d(h_dim, h_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(h_dim, h_dim, kernel_size=3, padding=1),
        )
        self.norm1 = nn.LayerNorm(h_dim)
        self.mlp = nn.Sequential(nn.LayerNorm(h_dim), SwiGLU(h_dim, h_dim * 2, dropout=0.02))
        self.out_proj = nn.Sequential(nn.LayerNorm(h_dim), nn.Linear(h_dim, action_dim))
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

    def forward(self, x_act: torch.Tensor, a0_est: torch.Tensor, tau: torch.Tensor,
                z_ctx: torch.Tensor, mu_psi: torch.Tensor, sigma_psi: torch.Tensor,
                k_mode: torch.Tensor, probe_flag: torch.Tensor, qdot_prev: torch.Tensor,
                fb_sum: torch.Tensor) -> torch.Tensor:
        h_dim = self.pos_emb.shape[-1]
        t_emb = self.tau_proj(sinusoidal_embedding(tau * 100.0, h_dim))
        c_in = torch.cat([z_ctx.mean(dim=1), mu_psi, sigma_psi, fb_sum, qdot_prev], dim=-1)
        cond = t_emb + self.ctx_proj(c_in) + self.k_emb(k_mode.clamp(1, 4)) + self.probe_emb(probe_flag.clamp(0, 1))
        h = self.in_proj(torch.cat([x_act, a0_est], dim=-1)) + self.pos_emb[:, :x_act.shape[1]] + cond.unsqueeze(1)
        h = h + 0.5 * self.conv_blk(self.norm1(h).transpose(1, 2)).transpose(1, 2)
        h = h + self.mlp(h)
        return self.out_proj(h)


class CFPIResidualFlowDiT(nn.Module):
    """Base Flow Trunk + Full-Mode `CFPIPolicyImproverAdapter` + Vanishing SPD Riemannian Metric + `CFPI-Distill`."""

    def __init__(self, dim: int = 384, action_dim: int = 14, horizon: int = 16,
                 belief_dim: int = 16, depth: int = 6, heads: int = 8, fut_dim: int = 64):
        super().__init__()
        self.dim = dim
        self.horizon = horizon
        self.action_dim = action_dim

        # 1. Clean base flow trunk (100% compatible with `aux_best.pt`)
        self.act_in = nn.Linear(action_dim, dim)
        self.act_pos = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.act_vel_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, action_dim))
        self.tau_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.z_cond = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.stride_cond = nn.Sequential(nn.Linear(1, dim // 2), nn.SiLU(), nn.Linear(dim // 2, dim))
        self.blocks = nn.ModuleList([CFBridgeDiTBlock(dim, heads=heads, has_fb_stream=False) for _ in range(depth)])

        # 2. Full-Mode JEPA Counterfactual Policy Improver (`dv_CFPI`, active for ALL `k in {2,3,4}`)
        self.cfpi_adapter = CFPIPolicyImproverAdapter(
            dim=dim, action_dim=action_dim, horizon=horizon, belief_dim=belief_dim, fut_dim=fut_dim,
        )

        # 3. Vanishing SPD Riemannian Projector
        riem_in = dim + 2 * belief_dim + (dim // 2) + 2 * horizon * action_dim + 16
        self.tau_riem = nn.Sequential(nn.Linear(16, 16), nn.SiLU())
        self.riem_ctx = nn.Sequential(
            nn.Linear(riem_in, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, horizon * action_dim),
        )
        nn.init.zeros_(self.riem_ctx[-1].weight)
        nn.init.zeros_(self.riem_ctx[-1].bias)
        self.riem_temp_logit = nn.Parameter(torch.tensor(-0.2))
        self.riem_gain = nn.Parameter(torch.tensor(0.55))

        # 4. Zero-Grad Distilled Lookahead Head
        self.amortized = CFPIAmortizedVelHead(dim=dim, action_dim=action_dim, horizon=horizon, belief_dim=belief_dim)

    def forward_base(self, x_act: torch.Tensor, tau: torch.Tensor, z_ctx: torch.Tensor,
                     dt_stride: torch.Tensor) -> torch.Tensor:
        B = x_act.shape[0]
        cond = (self.tau_mlp(sinusoidal_embedding(tau * 100.0, self.dim))
                + self.z_cond(z_ctx.mean(dim=1))
                + self.stride_cond(dt_stride.view(B, 1)))
        a = self.act_in(x_act) + self.act_pos[:, :x_act.shape[1]]
        for blk in self.blocks:
            a = blk(a, z_ctx, cond)
        return self.act_vel_out(a)

    def forward_vel(self, x_act: torch.Tensor, tau: torch.Tensor, z_ctx: torch.Tensor,
                    dt_stride: torch.Tensor, *, use_cfpi: bool = False,
                    mu_psi: torch.Tensor = None, sigma_psi: torch.Tensor = None,
                    phys_hat: torch.Tensor = None, k_mode: torch.Tensor = None,
                    probe_flag: torch.Tensor = None, qdot_prev: torch.Tensor = None,
                    f_innov: torch.Tensor = None, contact_cue: torch.Tensor = None,
                    return_res: bool = False):
        v_base = self.forward_base(x_act, tau, z_ctx, dt_stride)
        if use_cfpi and mu_psi is not None:
            if phys_hat is None:
                phys_hat = torch.zeros((x_act.shape[0], 2), device=x_act.device, dtype=x_act.dtype)
            dv_res = self.cfpi_adapter(
                x_act, tau, z_ctx, mu_psi, sigma_psi, phys_hat, k_mode, probe_flag, qdot_prev,
                f_innov=f_innov, contact_cue=contact_cue,
            )
            v = v_base + dv_res
            return (v, dv_res) if return_res else v
        return (v_base, torch.zeros_like(v_base)) if return_res else v_base

    def apply_vanishing_riemannian(
        self, x_act: torch.Tensor, a0: torch.Tensor, g_raw: torch.Tensor,
        delta_cf: torch.Tensor, tau: torch.Tensor, z_ctx: torch.Tensor,
        mu_psi: torch.Tensor, sigma_psi: torch.Tensor, fb_sum: torch.Tensor,
        *, tcd_scale: float = 0.16, kappa_gap: float = 0.065, eps_reg: float = 2.5e-4,
    ):
        B, H, A = g_raw.shape
        t_emb16 = self.tau_riem(sinusoidal_embedding(tau * 100.0, 16))
        feat = torch.cat([
            z_ctx.mean(dim=1).detach(), mu_psi.detach(), sigma_psi.detach(), fb_sum.detach(),
            x_act.reshape(B, -1).detach(), a0.reshape(B, -1).detach(), t_emb16,
        ], dim=-1)
        log_w = 0.60 * torch.tanh(self.riem_gain) * torch.tanh(self.riem_ctx(feat)).reshape(B, H, A)
        sqrt_w = torch.exp(0.5 * log_w)
        u = sqrt_w * g_raw
        lam = 0.32 * torch.sigmoid(self.riem_temp_logit)
        u_l = torch.cat([u[:, :1], u[:, :-1]], dim=1)
        u_r = torch.cat([u[:, 1:], u[:, -1:]], dim=1)
        m_g = sqrt_w * ((1.0 - lam) * u + (0.5 * lam) * (u_l + u_r))
        step_dir = m_g / torch.sqrt(m_g.norm(dim=(1, 2), keepdim=True).pow(2) + (eps_reg ** 2))
        tau_norm = ((tau.view(B, 1, 1) - 0.08) / 0.80).clamp(0.0, 1.0)
        w_tau = torch.sin(math.pi * tau_norm)
        gate_cf = torch.tanh(delta_cf.view(B, 1, 1) / kappa_gap)
        dv_tcd = tcd_scale * w_tau * gate_cf * step_dir
        return dv_tcd, step_dir, log_w


class _CFPIJEPABasePolicy(nn.Module):
    """Shared Cross-Platform Inference Engine for `CFPI-JEPA`, `CFPI-Distill`, & `AAWR-Flow`."""

    def _public_contact_gate(self, pc_seq: torch.Tensor, st_seq: torch.Tensor) -> torch.Tensor:
        xyz = pc_seq[:, -1, :, :3].float()
        st = st_seq[:, -1].float()
        max_dens = torch.zeros((xyz.shape[0],), device=xyz.device, dtype=torch.float32)
        tips = self.belief_filter.compute_public_tips(st.unsqueeze(1))
        rad = 0.070 if self.belief_filter.tip_offset > 0.0 else 0.075
        mult = 14.0 if self.belief_filter.tip_offset > 0.0 else 10.0
        for tip in tips:
            d2 = (xyz - tip).pow(2).sum(dim=-1)
            dens = (torch.exp(-d2 / (rad ** 2)).mean(dim=-1) * mult).clamp(0.0, 1.5)
            max_dens = torch.maximum(max_dens, dens)
        return ((max_dens - 0.14) / 0.36).clamp(0.0, 1.0)

    def compute_contact_cue(self, pc_seq: torch.Tensor, st_seq: torch.Tensor) -> torch.Tensor:
        c_gate = self._public_contact_gate(pc_seq, st_seq)
        if st_seq.shape[-1] >= 44:
            grip_eng = (st_seq[:, -1, 42:44].amin(dim=-1) < 0.62).float()
        else:
            qdot_p = self._extract_qdot_prev(st_seq)
            grip_eng = (qdot_p[:, -1] < 0.05).float()
        in_grasp = (c_gate > 0.28).float() * grip_eng
        return torch.stack([c_gate, in_grasp], dim=-1)

    def current_fut_repr(self, z_slots: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.slot_to_fut(z_slots), dim=-1) * self.fut_scale

    @torch.no_grad()
    def update_ema(self, decay: float = 0.994):
        for p_o, p_t in zip(self._wm_src_encoder().parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)
        for p_o, p_t in zip(self.slot_to_fut.parameters(), self.target_proj.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)

    @torch.no_grad()
    def freeze_world_and_load_base_policy(self, aux_ckpt_weights: dict):
        self.wm_encoder.load_state_dict(self._wm_src_encoder().state_dict())
        for m in (self.wm_encoder, self.world, self.belief_filter, self.slot_to_fut, self.cur_phys_head):
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()
        self.wm_frozen = True

        enc_sd = {k[len('encoder.'):]: v.clone() for k, v in aux_ckpt_weights.items() if k.startswith('encoder.')}
        self.encoder.load_state_dict(enc_sd, strict=True)
        dit_sd = self.dit.state_dict()
        for k, v in aux_ckpt_weights.items():
            if k.startswith('dit.'):
                dk = k[len('dit.'):]
                if (dk in dit_sd and dit_sd[dk].shape == v.shape
                        and not dk.startswith(('cfpi_adapter.', 'tau_riem.', 'riem_', 'amortized.'))):
                    dit_sd[dk] = v.clone()
        self.dit.load_state_dict(dit_sd, strict=True)

        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()
        for n, p in self.dit.named_parameters():
            if not n.startswith(('cfpi_adapter.', 'tau_riem.', 'riem_', 'amortized.')):
                p.requires_grad_(False)
        if hasattr(self, 'rec_branch'):
            for p in self.rec_branch.parameters():
                p.requires_grad_(False)
            self.rec_branch.eval()

    def sample_cfpi(
        self, obs_tuple: tuple, task_id: torch.Tensor, dt_stride: torch.Tensor,
        *, steps: int = 16, mask_jepa: bool = False, aawr_only: bool = False,
        adaptive_horizon: bool = False, distilled: bool = False, fixed_k: int = 2,
        belief_carry: dict = None, tcd_scale: float = 0.12, base_switch_cost: float = 0.020,
        lcb_beta: float = 0.30, allow_probe: bool = True, mask_phys_info: bool = False,
        passive_belief: bool = False, uncapped_voi: bool = False, allow_rec_branch: bool = True,
        generator: torch.Generator = None,
    ):
        """Unified Sampler supporting the complete Causal & RL Comparison Ladder:
          - `cfpi_masked_m1`    : `mask_jepa=True` -> frozen base trunk (`forward_base`, zero CFPI residual)
          - `aawr_flow`         : `aawr_only=True` -> Privileged-Critic AAWR residual flow (`k=fixed_k`, no JEPA world/probing)
          - `cfpi_fix_m1`       : `adaptive_horizon=False` -> CFPI residual flow + vanishing JEPA at fixed `k`
          - `cfpi_noprobe`      : `adaptive_horizon=True, allow_probe=False` -> CFPI + adaptive horizon without probing
          - `cfpi_probe_mask`   : `adaptive_horizon=True, allow_probe=True, mask_phys_info=True` -> executes bit-for-bit
                                  identical learned probe `a_probe`, then masks post-probe physical belief/innovation!
          - `cfpi_adapt` (Full) : `adaptive_horizon=True, allow_probe=True, mask_phys_info=False` -> Full `CFPI-JEPA`!
          - `cfpi_distill`      : `distilled=True, adaptive_horizon=True` -> Zero-grad fast `CFPI-Distill`!
        """
        with torch.no_grad():
            need_wm = (not mask_jepa) and (not aawr_only)
            z_pol, z_wm, pc_seq, st_seq = self._encode_obs(obs_tuple, task_id, dt_stride, use_wm=need_wm)
            B = z_pol.shape[0]
            device = z_pol.device

            if mask_jepa:
                x_act = torch.randn((B, self.horizon, self.action_dim), device=device, generator=generator)
                taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
                dt = 1.0 / steps
                for i in range(steps):
                    v = self.dit.forward_base(x_act, taus[i].expand(B), z_pol, dt_stride)
                    x_act = x_act + dt * v
                return x_act.clamp(-1.0, 1.0), {'k_star': torch.full((B,), fixed_k, dtype=torch.long, device=device)}

            qdot_prev = self._extract_qdot_prev(st_seq)
            c_gate = self._public_contact_gate(pc_seq, st_seq)
            if st_seq.shape[-1] >= 44:
                grip_eng = (st_seq[:, -1, 42:44].amin(dim=-1) < 0.62).float()
            else:
                grip_eng = (qdot_prev[:, -1] < 0.05).float()
            in_grasp = (c_gate > 0.28).float() * grip_eng
            cc_vec = torch.stack([c_gate, in_grasp], dim=-1)

            if aawr_only:
                # Fair Privileged-Critic AAWR-Flow baseline: full residual flow adapter with neutral belief prior, no JEPA world/probing
                x_act = torch.randn((B, self.horizon, self.action_dim), device=device, generator=generator)
                taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
                dt = 1.0 / steps
                mu_z = torch.zeros((B, self.belief_dim), device=device, dtype=z_pol.dtype)
                sig_o = torch.ones((B, self.belief_dim), device=device, dtype=z_pol.dtype)
                ph_z = torch.zeros((B, 2), device=device, dtype=z_pol.dtype)
                km = torch.full((B,), int(fixed_k), dtype=torch.long, device=device)
                pf = torch.zeros((B,), dtype=torch.long, device=device)
                for i in range(steps):
                    v = self.dit.forward_vel(
                        x_act, taus[i].expand(B), z_pol, dt_stride, use_cfpi=True,
                        mu_psi=mu_z, sigma_psi=sig_o, phys_hat=ph_z, k_mode=km, probe_flag=pf,
                        qdot_prev=qdot_prev, contact_cue=cc_vec,
                    )
                    x_act = x_act + dt * v
                return x_act.clamp(-1.0, 1.0), {'k_star': km}

            cur_r = self.current_fut_repr(z_wm)
            f_innov = None
            f_pred_prev = belief_carry.get('f_pred_next') if belief_carry is not None else None
            if f_pred_prev is not None and f_pred_prev.shape == cur_r.shape:
                f_innov = cur_r - f_pred_prev.to(device)
            mu_psi, sigma_psi, _, next_carry = self.belief_filter(
                pc_seq, st_seq, belief_carry=belief_carry, f_cur=cur_r, f_pred_prev=f_pred_prev,
            )
            prev_c_steps = (
                belief_carry['contact_steps'].to(device)
                if (belief_carry is not None and 'contact_steps' in belief_carry)
                else torch.zeros((B,), device=device, dtype=torch.float32)
            )

            prev_prb_done = (
                belief_carry['probe_done'].to(device)
                if (belief_carry is not None and 'probe_done' in belief_carry)
                else torch.zeros((B,), device=device, dtype=torch.float32)
            )
            prev_just_prb = (
                belief_carry['just_probed'].to(device)
                if (belief_carry is not None and 'just_probed' in belief_carry)
                else torch.zeros((B,), device=device, dtype=torch.float32)
            )
            prev_anom = (
                belief_carry['anom_latch'].to(device)
                if (belief_carry is not None and 'anom_latch' in belief_carry)
                else torch.zeros((B,), device=device, dtype=torch.float32)
            )
            eff_c_steps = prev_c_steps * in_grasp
            eff_prb_done = prev_prb_done * in_grasp
            just_probed = prev_just_prb * in_grasp
            p_elig = c_gate * in_grasp * (eff_c_steps < 3.0).float() * (eff_prb_done < 0.5).float() * (1.0 if allow_probe else 0.0)

            next_carry['prec_accum'] = (next_carry['prec_accum'] * in_grasp.view(B, 1)).detach()
            next_carry['eta_accum'] = (next_carry['eta_accum'] * in_grasp.view(B, 1)).detach()
            next_carry['contact_steps'] = (eff_c_steps + in_grasp).detach()
            next_carry['probe_done'] = eff_prb_done.detach()

            # Exact Pre-Probe & Masked-Probe Invariance (`max|a_real - a_mask| == 0.0` up to & including probe!),
            # plus optional `passive_belief=True` ablation updating belief from natural closed-grasp transitions (`in_grasp > 0.5` after >=1 step).
            passive_ready = (
                (in_grasp > 0.5)
                if (passive_belief and f_pred_prev is not None)
                else torch.zeros_like(eff_prb_done, dtype=torch.bool)
            )
            bel_ready_mask = (eff_prb_done > 0.5) | passive_ready
            if mask_phys_info or not bel_ready_mask.any():
                mu_psi = torch.zeros_like(mu_psi)
                sigma_psi = torch.ones_like(sigma_psi)
                phys_hat = torch.zeros((B, 2), device=device, dtype=mu_psi.dtype)
                f_innov = None
                next_carry['anom_latch'] = torch.zeros((B,), device=device, dtype=torch.float32)
            else:
                raw_ph = self.belief_filter.phys_probe_mean(mu_psi.float())  # [log_m, mu - 0.70]
                bel_mask_f = bel_ready_mask.float()
                mass_dev = ((raw_ph[:, 0].abs() - 0.30) / 0.25).clamp(0.0, 1.0) * bel_mask_f
                slip_dev = ((-0.22 - raw_ph[:, 1]) / 0.20).clamp(0.0, 1.0) * bel_mask_f
                raw_anom = torch.maximum(mass_dev, slip_dev)
                anom_latch = torch.maximum(0.86 * prev_anom * in_grasp, raw_anom)
                next_carry['anom_latch'] = anom_latch.detach()
                w_b = anom_latch.view(B, 1).to(mu_psi.dtype)
                mu_psi = w_b * mu_psi
                sigma_psi = 1.0 - w_b * (1.0 - sigma_psi)
                phys_hat = (w_b.float() * raw_ph).to(mu_psi.dtype)
                if f_innov is not None:
                    w_inn = (anom_latch * (0.35 + 0.65 * just_probed)).view(B, 1, 1).to(f_innov.dtype)
                    f_innov = f_innov * w_inn if float(w_inn.max().item()) > 1e-4 else None

            arm_mask = self.arm_mask.to(device)
            if adaptive_horizon:
                M = 4
                k_modes = torch.tensor([2, 2, 3, 4], device=device, dtype=torch.long).repeat(B)
                p_flags = torch.tensor([1, 0, 0, 0], device=device, dtype=torch.long).repeat(B)
                dt_modes = (0.25 * k_modes.float()) if getattr(self, 'multi_stride_dit', False) else dt_stride.repeat_interleave(M, 0)
            else:
                M = 1
                k_modes = torch.full((B,), int(fixed_k), device=device, dtype=torch.long)
                p_flags = torch.zeros((B,), device=device, dtype=torch.long)
                dt_modes = dt_stride

            BM = B * M
            zp_m = z_pol.repeat_interleave(M, 0) if M > 1 else z_pol
            zw_m = z_wm.repeat_interleave(M, 0) if M > 1 else z_wm
            mp_m = mu_psi.repeat_interleave(M, 0) if M > 1 else mu_psi
            sp_m = sigma_psi.repeat_interleave(M, 0) if M > 1 else sigma_psi
            ph_m = phys_hat.repeat_interleave(M, 0) if M > 1 else phys_hat
            cr_m = cur_r.repeat_interleave(M, 0) if M > 1 else cur_r
            tid_m = task_id.repeat_interleave(M, 0) if M > 1 else task_id
            qd_m = qdot_prev.repeat_interleave(M, 0) if M > 1 else qdot_prev
            cg_m = c_gate.repeat_interleave(M, 0) if M > 1 else c_gate
            pe_m = p_elig.repeat_interleave(M, 0) if M > 1 else p_elig
            cc_m = cc_vec.repeat_interleave(M, 0) if M > 1 else cc_vec
            fin_m = f_innov.repeat_interleave(M, 0) if (M > 1 and f_innov is not None) else f_innov

            u_star_m, v_log_m = self.world.optimal_anchor(zw_m.float(), mp_m.float(), sp_m.float(), tid_m, dt_modes.float())
            eps_b = torch.randn((B, self.horizon, self.action_dim), device=device, generator=generator)
            x_act = eps_b.repeat_interleave(M, 0) if M > 1 else eps_b
            taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
            dt = 1.0 / steps

        mid_fb_sum = None
        mid_delta_cf = None
        cached_dv_base = None
        dv_norms = []
        mid_step = steps // 2

        for i in range(steps):
            tau_c = taus[i]
            tau_f = float(tau_c)
            tau_vec = tau_c.expand(BM)
            with torch.no_grad():
                v_b, dv_cf = self.dit.forward_vel(
                    x_act, tau_vec, zp_m, dt_modes, use_cfpi=True,
                    mu_psi=mp_m, sigma_psi=sp_m, phys_hat=ph_m,
                    k_mode=k_modes, probe_flag=p_flags, qdot_prev=qd_m, f_innov=fin_m, contact_cue=cc_m,
                    return_res=True,
                )
                bel_eng = (mp_m.float().norm(dim=-1) / 0.10).clamp(0.0, 1.0)
                eng_sig = cc_m[:, 1].float() if self.action_dim == 14 else cc_m[:, :2].amax(dim=-1).float()
                base_fl = 0.12 if self.action_dim == 14 else 0.25
                c_eng = torch.maximum(torch.maximum(base_fl + (1.0 - base_fl) * eng_sig, p_flags.float()), bel_eng)
                v = v_b - (1.0 - c_eng.view(BM, 1, 1).to(dv_cf.dtype)) * dv_cf

            if tcd_scale > 0.0 and (0.10 <= tau_f <= 0.86):
                g_env = c_eng.view(BM, 1, 1)
                if not distilled:
                    if cached_dv_base is None or ((i - 3) % 3 == 0):
                        g_diag = self.world.compute_vanishing_guidance(
                            zw_m, mp_m, sp_m, cr_m, self.belief_filter,
                            x_act, v, tau_vec, tid_m, dt_modes, k_modes, p_flags, qd_m, arm_mask,
                            contact_gate=cg_m, probe_elig=pe_m, u_star=u_star_m, v_logit=v_log_m, f_innov=fin_m,
                            lcb_beta=lcb_beta, base_switch_cost=base_switch_cost, uncapped_voi=uncapped_voi,
                        )
                        with torch.no_grad():
                            dv_tcd, step_dir, _ = self.dit.apply_vanishing_riemannian(
                                x_act, g_diag['a0'].to(x_act.dtype), g_diag['g_raw'].to(x_act.dtype),
                                g_diag['delta_cf'].to(x_act.dtype), tau_vec, zp_m, mp_m, sp_m,
                                g_diag['fb_sum'].to(x_act.dtype), tcd_scale=tcd_scale,
                            )
                            dv_tcd = dv_tcd * g_env.to(dv_tcd.dtype)
                            cached_dv_base = (tcd_scale * g_env.to(x_act.dtype)
                                              * torch.tanh(g_diag['delta_cf'].to(x_act.dtype).view(BM, 1, 1) / 0.065) * step_dir)
                    else:
                        with torch.no_grad():
                            tau_n = ((tau_vec.view(BM, 1, 1) - 0.08) / 0.80).clamp(0.0, 1.0)
                            dv_tcd = torch.sin(math.pi * tau_n) * cached_dv_base
                    with torch.no_grad():
                        v = v + dv_tcd.to(v.dtype)
                        dv_norms.append(float(dv_tcd.float().norm(dim=(1, 2)).mean().item()))
                else:
                    with torch.no_grad():
                        a0_est = (x_act + tau_f * v).clamp(-1.0, 1.0)
                        if i == mid_step or (mid_fb_sum is None and tau_f <= 0.55):
                            ng = self.world.evaluate_modes_nograd(
                                zw_m, mp_m, sp_m, cr_m, self.belief_filter,
                                a0_est, tid_m, dt_modes, k_modes, p_flags, qd_m, arm_mask,
                                contact_gate=cg_m, probe_elig=pe_m, u_star=u_star_m, v_logit=v_log_m, f_innov=fin_m,
                                lcb_beta=lcb_beta, base_switch_cost=base_switch_cost, uncapped_voi=uncapped_voi,
                            )
                            mid_fb_sum = ng['fb_sum'].to(x_act.dtype)
                            mid_delta_cf = ng['delta_cf'].to(x_act.dtype)
                        if mid_fb_sum is not None:
                            raw_am = self.dit.amortized(
                                x_act, a0_est, tau_vec, zp_m, mp_m, sp_m, k_modes, p_flags, qd_m, mid_fb_sum
                            )
                            tau_n = ((tau_vec.view(BM, 1, 1) - 0.08) / 0.80).clamp(0.0, 1.0)
                            dv_am = g_env.to(raw_am.dtype) * torch.sin(math.pi * tau_n) * torch.tanh(mid_delta_cf.view(BM, 1, 1) / 0.065) * raw_am
                            v = v + dv_am.to(v.dtype)
                            dv_norms.append(float(dv_am.float().norm(dim=(1, 2)).mean().item()))

            x_act = (x_act + dt * v).detach()

        cand_acts = x_act.clamp(-1.0, 1.0)
        with torch.no_grad():
            pe_fin = pe_m
            if M > 1:
                nom_m1 = cand_acts[1::M]
                grip_mask = (1.0 - arm_mask) > 0.5
                if grip_mask.any():
                    g_vals = nom_m1[:, :2, grip_mask]
                    holding = ((g_vals.amin(dim=1) < 0.15) & ((g_vals[:, 1] - g_vals[:, 0]) < 0.25)).any(dim=-1)
                    pe_fin = pe_m * holding.float().repeat_interleave(M, 0)
            fin_eval = self.world.evaluate_modes_nograd(
                zw_m, mp_m, sp_m, cr_m, self.belief_filter,
                cand_acts, tid_m, dt_modes, k_modes, p_flags, qd_m, arm_mask,
                contact_gate=cg_m, probe_elig=pe_fin, u_star=u_star_m, v_logit=v_log_m, f_innov=fin_m,
                lcb_beta=lcb_beta, base_switch_cost=base_switch_cost, uncapped_voi=uncapped_voi,
            )

            if M > 1:
                u_mat = fin_eval['u_mode'].reshape(B, M)
                best_m = u_mat.argmax(dim=-1)
                flat_idx = torch.arange(B, device=device) * M + best_m
                chosen_act = cand_acts[flat_idx]
                k_star = k_modes[flat_idx]
                probe_star = p_flags[flat_idx]
                f_fin = fin_eval['f_jepa'][flat_idx]
                delta_cf_sel = fin_eval['delta_cf'][flat_idx]
            else:
                chosen_act = cand_acts
                k_star = k_modes
                probe_star = p_flags
                f_fin = fin_eval['f_jepa']
                delta_cf_sel = fin_eval['delta_cf']

            f_all_h = f_fin.reshape(B, self.num_horizons, self.num_slots, self.fut_dim)
            w_h1 = ((k_star.float() - 2.0) / 2.0).clamp(0.0, 1.0).view(B, 1, 1)
            next_carry['f_pred_next'] = ((1.0 - w_h1) * f_all_h[:, 0] + w_h1 * f_all_h[:, 1]).detach()
            next_carry['probe_done'] = torch.maximum(next_carry['probe_done'], probe_star.float()).detach()
            next_carry['just_probed'] = probe_star.float().detach()

            prev_ever_g = (
                belief_carry['ever_grasped'].to(device)
                if (belief_carry is not None and 'ever_grasped' in belief_carry)
                else torch.zeros((B,), device=device, dtype=torch.float32)
            )
            hist_held = (
                (st_seq[:, :-1, 42:44].amin(dim=(1, 2)) < 0.50).float()
                if (st_seq.shape[1] > 1 and st_seq.shape[-1] >= 44)
                else torch.zeros((B,), device=device, dtype=torch.float32)
            )
            ever_grasped = torch.maximum(torch.maximum(prev_ever_g, in_grasp), hist_held)
            next_carry['ever_grasped'] = ever_grasped.detach()

            prev_cmd_t = belief_carry.get('prev_cmd') if belief_carry is not None else None
            if prev_cmd_t is not None and prev_cmd_t.shape[-1] >= 14:
                intent_open = (prev_cmd_t.to(device)[:, [6, 13]].amax(dim=-1) > 0.25)
            else:
                intent_open = torch.zeros((B,), dtype=torch.bool, device=device)

            # JEPA Counterfactual Failure-to-Recovery Regime Switching (Clock-Deconfounded Recovery Flow):
            rec_active_val = 0.0
            if allow_rec_branch and getattr(self, 'has_rec_flow', False) and getattr(self, 'rec_flow_ready', None) is not None and bool(self.rec_flow_ready.item()):
                prev_rec = (
                    belief_carry['rec_latch'].to(device)
                    if (belief_carry is not None and 'rec_latch' in belief_carry)
                    else torch.zeros((B,), device=device, dtype=torch.float32)
                )
                u_out_sel = fin_eval['u_out'][flat_idx] if M > 1 else fin_eval['u_out']
                q_lcb_sel = fin_eval['q_lcb'][flat_idx] if M > 1 else fin_eval['q_lcb']
                u_st_sel = u_star_m[flat_idx] if M > 1 else u_star_m
                vl_sel = v_log_m[flat_idx] if M > 1 else v_log_m
                st_last = st_seq[:, -1]
                reg_logit = self.world.predict_cf_regime_logit(z_wm, task_id, u_st_sel, u_out_sel, q_lcb_sel, vl_sel, st_last)
                p_reg = torch.sigmoid(reg_logit)
                g_open = (st_last[:, 42:44].amin(dim=-1) > 0.70)
                tcp_far = ((st_last[:, 28:31] - st_last[:, 35:38]).norm(dim=-1) > 0.23)
                biman_pre_rend = (task_id == 0) & tcp_far & (st_last[:, 44] >= 0.32) & (st_last[:, 44] <= 0.55)
                unintended_drop = (ever_grasped > 0.5) & (~intent_open) & g_open & biman_pre_rend
                cf_rec_viable = (torch.sigmoid(vl_sel.float()) > 0.12) | (p_reg > 0.005)
                trig_rec = (unintended_drop & cf_rec_viable).float()
                rec_latch = torch.maximum(prev_rec, trig_rec)
                next_carry['rec_latch'] = rec_latch.detach()
                rec_active_val = float((rec_latch > 0.5).float().mean().item())
                if (rec_latch > 0.5).any():
                    rec_act = self.sample_recovery_flow(obs_tuple, task_id, steps=steps, generator=generator)
                    use_r = (rec_latch > 0.5)
                    chosen_act = torch.where(use_r[:, None, None], rec_act.to(chosen_act.dtype), chosen_act)
                    k_rec = torch.full_like(k_star, 3)
                    k_star = torch.where(use_r, k_rec, k_star)
                    probe_star = torch.where(use_r, torch.zeros_like(probe_star), probe_star)

            next_carry['prev_cmd'] = chosen_act[:, :2].mean(dim=1).detach()

        return chosen_act, {
            'k_star': k_star,
            'probe_star': probe_star,
            'belief_carry': next_carry,
            'delta_cf': delta_cf_sel,
            'dv_norm_mean': float(sum(dv_norms) / max(len(dv_norms), 1)),
            'sigma_psi_mean': float(sigma_psi.mean().item()),
            'bel_norm_mean': float(mu_psi.float().norm(dim=-1).mean().item()),
            'rec_active': rec_active_val,
        }

    # Backward-compatible alias for evaluators calling `sample_tcd_jepa`
    sample_tcd_jepa = sample_cfpi


class ClockFreeRecoveryFlowBranch(nn.Module):
    """Clock-Deconfounded Counterfactual Drop-Recovery Flow (`v_rec`), warm-started from `aux_best.pt`
    and trained exclusively on verified `priv_phys_rec` dropped-object trajectories with `st[..., 44] = 0.35`."""

    def __init__(self, encoder_template: nn.Module, dim: int = 384, action_dim: int = 14,
                 horizon: int = 16, depth: int = 6, heads: int = 8):
        super().__init__()
        self.dim = dim
        self.horizon = horizon
        self.action_dim = action_dim
        self.enc = copy.deepcopy(encoder_template)
        self.act_in = nn.Linear(action_dim, dim)
        self.act_pos = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.act_vel_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, action_dim))
        self.tau_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.z_cond = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.stride_cond = nn.Sequential(nn.Linear(1, dim // 2), nn.SiLU(), nn.Linear(dim // 2, dim))
        self.blocks = nn.ModuleList([CFBridgeDiTBlock(dim, heads=heads, has_fb_stream=False) for _ in range(depth)])

    @staticmethod
    def deconfound_clock(st: torch.Tensor) -> torch.Tensor:
        st_c = st.clone()
        if st_c.shape[-1] >= 45:
            st_c[..., 44] = 0.35
        return st_c

    def encode_ctx(self, pc: torch.Tensor, dg: torch.Tensor, dc: torch.Tensor,
                   st: torch.Tensor, task_id: torch.Tensor, dt_stride: torch.Tensor) -> torch.Tensor:
        st_c = self.deconfound_clock(st)
        z_s, z_p = self.enc(pc, dg, dc, st_c, task_id, dt_stride, drop_wrist_prob=0.0, drop_prec_prob=0.0)
        return torch.cat([z_s, z_p], dim=1)

    def forward_vel(self, x_act: torch.Tensor, tau: torch.Tensor, z_ctx: torch.Tensor,
                    dt_stride: torch.Tensor) -> torch.Tensor:
        B = x_act.shape[0]
        cond = (self.tau_mlp(sinusoidal_embedding(tau * 100.0, self.dim))
                + self.z_cond(z_ctx.mean(dim=1))
                + self.stride_cond(dt_stride.view(B, 1)))
        a = self.act_in(x_act) + self.act_pos[:, :x_act.shape[1]]
        for blk in self.blocks:
            a = blk(a, z_ctx, cond)
        return self.act_vel_out(a)


class CFPIJEPARoboTwinPolicy(_CFPIJEPABasePolicy):
    """Counterfactual Policy-Improving JEPA-Flow for RoboTwin 2.0 (14-DoF Bimanual, 4 Tasks)."""

    def __init__(self, state_dim: int = 46, action_dim: int = 14, dim: int = 384,
                 num_slots: int = 10, patches_per_view: int = 32, horizon: int = 16,
                 num_horizons: int = 4, fut_dim: int = 64, dec_dim: int = 32,
                 belief_dim: int = 16, phys_dim: int = 24, hist_len: int = 4,
                 depth: int = 6, left_tcp_slice=(28, 31), right_tcp_slice=(35, 38), num_tasks: int = 8):
        super().__init__()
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
        self.multi_stride_dit = True

        arm_m = torch.ones(action_dim, dtype=torch.float32)
        arm_m[[6, 13]] = 0.25
        self.register_buffer('arm_mask', arm_m)
        self.register_buffer('phys_mean', torch.zeros(phys_dim))
        self.register_buffer('phys_std', torch.ones(phys_dim))

        self.encoder = HybridDINO3DEncoderV52(
            state_dim=state_dim, dim=dim, num_slots=num_slots, patches_per_view=patches_per_view,
            hist_len=hist_len, left_tcp_slice=left_tcp_slice, right_tcp_slice=right_tcp_slice, num_tasks=num_tasks,
        )
        self.slot_to_fut = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, fut_dim))
        self.cur_phys_head = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, phys_dim))

        self.target_encoder = copy.deepcopy(self.encoder.slot_enc)
        self.target_proj = copy.deepcopy(self.slot_to_fut)
        for p in list(self.target_encoder.parameters()) + list(self.target_proj.parameters()):
            p.requires_grad_(False)

        self.belief_filter = UnifiedCausalBeliefFilter(
            state_dim=state_dim, action_dim=action_dim, dim=dim, fut_dim=fut_dim,
            belief_dim=belief_dim, num_slots=num_slots,
            tcp_slices=(left_tcp_slice, right_tcp_slice), quat_slices=((31, 35), (38, 42)),
            grip_slice=(42, 44), grip_in_01=True, tip_offset=0.155, q_dim=14,
        )
        self.world = CFPIWorldDecisionModel(
            dim=dim, num_slots=num_slots, action_dim=action_dim, horizon=horizon,
            num_horizons=num_horizons, fut_dim=fut_dim, dec_dim=dec_dim,
            belief_dim=belief_dim, phys_dim=phys_dim, num_tasks=num_tasks,
        )
        self.wm_encoder = copy.deepcopy(self.encoder.slot_enc)
        for p in self.wm_encoder.parameters():
            p.requires_grad_(False)
        self.wm_frozen = False

        self.dit = CFPIResidualFlowDiT(
            dim=dim, action_dim=action_dim, horizon=horizon, belief_dim=belief_dim,
            depth=depth, fut_dim=fut_dim,
        )
        self.bcp_head = BCPContinuationModule(dim=dim, action_dim=action_dim, horizon=horizon)
        self.has_rec_flow = True
        self.register_buffer('rec_flow_ready', torch.tensor(False, dtype=torch.bool))
        self.rec_branch = ClockFreeRecoveryFlowBranch(
            self.encoder, dim=dim, action_dim=action_dim, horizon=horizon, depth=depth,
        )

    @torch.no_grad()
    def init_recovery_flow_from_aux(self, aux_ckpt_weights: dict):
        enc_sd = {k[len('encoder.'):]: v.clone() for k, v in aux_ckpt_weights.items() if k.startswith('encoder.')}
        self.rec_branch.enc.load_state_dict(enc_sd, strict=True)
        self.rec_branch.enc.state_mean.copy_(self.encoder.state_mean)
        self.rec_branch.enc.state_std.copy_(self.encoder.state_std)
        self.rec_branch.enc.sync_norm_stats()
        rb_sd = self.rec_branch.state_dict()
        for k, v in aux_ckpt_weights.items():
            if k.startswith('dit.'):
                dk = k[len('dit.'):]
                if dk in rb_sd and rb_sd[dk].shape == v.shape:
                    rb_sd[dk] = v.clone()
        self.rec_branch.load_state_dict(rb_sd, strict=True)

    @torch.no_grad()
    def sample_recovery_flow(self, obs_tuple: tuple, task_id: torch.Tensor, steps: int = 16,
                             generator: torch.Generator = None) -> torch.Tensor:
        pc, dg, dc, st = obs_tuple
        B = pc.shape[0]
        device = pc.device
        dt_r = torch.full((B,), 0.75, device=device, dtype=torch.float32)
        z_ctx = self.rec_branch.encode_ctx(pc, dg, dc, st, task_id, dt_r)
        x_act = torch.randn((B, self.horizon, self.action_dim), device=device, generator=generator)
        taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
        dt = 1.0 / steps
        for i in range(steps):
            v = self.rec_branch.forward_vel(x_act, taus[i].expand(B), z_ctx, dt_r)
            x_act = x_act + dt * v
        return x_act.clamp(-1.0, 1.0)

    def _wm_src_encoder(self):
        return self.encoder.slot_enc

    def _extract_qdot_prev(self, st_seq: torch.Tensor) -> torch.Tensor:
        st_cur = st_seq[:, -1]
        out = (st_cur[:, 14:28] * 0.50).clone()
        out[:, [6, 13]] = st_cur[:, 42:44] * 2.0 - 1.0
        return out.clamp(-1.0, 1.0)

    def set_norm_stats(self, state_mean, state_std, phys_mean, phys_std):
        self.encoder.state_mean.copy_(torch.as_tensor(state_mean, dtype=torch.float32))
        self.encoder.state_std.copy_(torch.as_tensor(state_std, dtype=torch.float32).clamp(min=1e-2))
        self.encoder.sync_norm_stats()
        self.target_encoder.state_mean.copy_(self.encoder.state_mean)
        self.target_encoder.state_std.copy_(self.encoder.state_std)
        self.target_encoder.sync_norm_stats()
        self.wm_encoder.state_mean.copy_(self.encoder.state_mean)
        self.wm_encoder.state_std.copy_(self.encoder.state_std)
        self.wm_encoder.sync_norm_stats()
        self.rec_branch.enc.state_mean.copy_(self.encoder.state_mean)
        self.rec_branch.enc.state_std.copy_(self.encoder.state_std)
        self.rec_branch.enc.sync_norm_stats()
        self.phys_mean.copy_(torch.as_tensor(phys_mean, dtype=torch.float32))
        self.phys_std.copy_(torch.as_tensor(phys_std, dtype=torch.float32).clamp(min=1e-2))

    def norm_phys(self, phys: torch.Tensor) -> torch.Tensor:
        return ((phys - self.phys_mean) / self.phys_std).clamp(-4.0, 4.0) * 0.5

    @torch.no_grad()
    def encode_single_target(self, pc_h, dg_h, dc_h, st_h, task_id):
        dt_canon = torch.full((task_id.shape[0],), 0.5, device=task_id.device, dtype=torch.float32)
        zh = self.target_encoder(pc_h, dg_h, dc_h, st_h, task_id, dt_canon, drop_wrist_prob=0.0)
        return F.normalize(self.target_proj(zh), dim=-1) * self.fut_scale, zh

    @torch.no_grad()
    def encode_target_horizons(self, pc_list, dg_list, dc_list, state_list, task_id, return_zh: bool = False):
        feats, zhs = [], []
        for pc_h, dg_h, dc_h, st_h in zip(pc_list, dg_list, dc_list, state_list):
            fh, zh = self.encode_single_target(pc_h, dg_h, dc_h, st_h, task_id)
            feats.append(fh)
            if return_zh:
                zhs.append(zh)
        cat_f = torch.cat(feats, dim=1)
        return (cat_f, zhs) if return_zh else cat_f

    def _encode_obs(self, obs_tuple: tuple, task_id: torch.Tensor, dt_stride: torch.Tensor, use_wm: bool = True):
        pc, dg, dc, st = obs_tuple
        z_slots, z_prec = self.encoder(pc, dg, dc, st, task_id, dt_stride, drop_wrist_prob=0.0, drop_prec_prob=0.0)
        z_pol = torch.cat([z_slots, z_prec], dim=1)
        z_wm = self.wm_encoder(pc, dg, dc, st, task_id, dt_stride, drop_wrist_prob=0.0) if use_wm else None
        return z_pol, z_wm, pc, st


class CFPIJEPAManiSkillPolicy(_CFPIJEPABasePolicy):
    """Counterfactual Policy-Improving JEPA-Flow for ManiSkill3 (`StackCube` + `PickCube`)."""

    def __init__(self, state_dim: int = 32, action_dim: int = 4, dim: int = 320,
                 num_slots: int = 8, num_patches: int = 48, horizon: int = 12,
                 num_horizons: int = 4, fut_dim: int = 64, dec_dim: int = 32,
                 belief_dim: int = 16, phys_dim: int = 12, hist_len: int = 4,
                 depth: int = 6, tcp_slice=(18, 21), goal_slice=(25, 28), num_tasks: int = 4):
        super().__init__()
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
        self.multi_stride_dit = False

        arm_m = torch.tensor([1.0, 1.0, 1.0, 0.20], dtype=torch.float32)
        self.register_buffer('arm_mask', arm_m)
        self.register_buffer('phys_mean', torch.zeros(phys_dim))
        self.register_buffer('phys_std', torch.ones(phys_dim))

        self.encoder = SalientLocalPointObjectEncoderV4(
            state_dim=state_dim, dim=dim, num_slots=num_slots, num_patches=num_patches,
            hist_len=hist_len, tcp_slice=tcp_slice, goal_slice=goal_slice, num_tasks=num_tasks,
        )
        self.slot_to_fut = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, fut_dim))
        self.cur_phys_head = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, phys_dim))

        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_proj = copy.deepcopy(self.slot_to_fut)
        for p in list(self.target_encoder.parameters()) + list(self.target_proj.parameters()):
            p.requires_grad_(False)

        self.belief_filter = UnifiedCausalBeliefFilter(
            state_dim=state_dim, action_dim=action_dim, dim=dim, fut_dim=fut_dim,
            belief_dim=belief_dim, num_slots=num_slots,
            tcp_slices=(tcp_slice,), quat_slices=None,
            grip_slice=(31, 32), grip_in_01=False, tip_offset=0.0, q_dim=9,
        )
        self.world = CFPIWorldDecisionModel(
            dim=dim, num_slots=num_slots, action_dim=action_dim, horizon=horizon,
            num_horizons=num_horizons, fut_dim=fut_dim, dec_dim=dec_dim,
            belief_dim=belief_dim, phys_dim=phys_dim, num_tasks=num_tasks,
        )
        self.wm_encoder = copy.deepcopy(self.encoder)
        for p in self.wm_encoder.parameters():
            p.requires_grad_(False)
        self.wm_frozen = False

        self.dit = CFPIResidualFlowDiT(
            dim=dim, action_dim=action_dim, horizon=horizon, belief_dim=belief_dim,
            depth=depth, fut_dim=fut_dim,
        )
        self.bcp_head = BCPContinuationModule(dim=dim, action_dim=action_dim, horizon=horizon)
        self.has_rec_flow = True
        self.register_buffer('rec_flow_ready', torch.tensor(False, dtype=torch.bool))
        self.rec_branch = ClockFreeRecoveryFlowBranch(
            self.encoder, dim=dim, action_dim=action_dim, horizon=horizon, depth=depth,
        )

    @torch.no_grad()
    def init_recovery_flow_from_aux(self, aux_ckpt_weights: dict):
        enc_sd = {k[len('encoder.'):]: v.clone() for k, v in aux_ckpt_weights.items() if k.startswith('encoder.')}
        self.rec_branch.enc.load_state_dict(enc_sd, strict=True)
        self.rec_branch.enc.state_mean.copy_(self.encoder.state_mean)
        self.rec_branch.enc.state_std.copy_(self.encoder.state_std)
        self.rec_branch.enc.sync_norm_stats()
        rb_sd = self.rec_branch.state_dict()
        for k, v in aux_ckpt_weights.items():
            if k.startswith('dit.'):
                dk = k[len('dit.'):]
                if dk in rb_sd and rb_sd[dk].shape == v.shape:
                    rb_sd[dk] = v.clone()
        self.rec_branch.load_state_dict(rb_sd, strict=True)

    @torch.no_grad()
    def sample_recovery_flow(self, obs_tuple: tuple, task_id: torch.Tensor, steps: int = 16,
                             generator: torch.Generator = None) -> torch.Tensor:
        pc, dg, dc, st = obs_tuple
        B = pc.shape[0]
        device = pc.device
        dt_r = torch.full((B,), 0.75, device=device, dtype=torch.float32)
        z_ctx = self.rec_branch.encode_ctx(pc, dg, dc, st, task_id, dt_r)
        x_act = torch.randn((B, self.horizon, self.action_dim), device=device, generator=generator)
        taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
        dt = 1.0 / steps
        for i in range(steps):
            v = self.rec_branch.forward_vel(x_act, taus[i].expand(B), z_ctx, dt_r)
            x_act = x_act + dt * v
        return x_act.clamp(-1.0, 1.0)

    def _wm_src_encoder(self):
        return self.encoder

    def _extract_qdot_prev(self, st_seq: torch.Tensor) -> torch.Tensor:
        return st_seq[:, -1, 28:32].clamp(-1.0, 1.0)

    def set_norm_stats(self, state_mean, state_std, phys_mean, phys_std):
        self.encoder.state_mean.copy_(torch.as_tensor(state_mean, dtype=torch.float32))
        self.encoder.state_std.copy_(torch.as_tensor(state_std, dtype=torch.float32).clamp(min=1e-2))
        self.target_encoder.state_mean.copy_(self.encoder.state_mean)
        self.target_encoder.state_std.copy_(self.encoder.state_std)
        self.wm_encoder.state_mean.copy_(self.encoder.state_mean)
        self.wm_encoder.state_std.copy_(self.encoder.state_std)
        self.phys_mean.copy_(torch.as_tensor(phys_mean, dtype=torch.float32))
        self.phys_std.copy_(torch.as_tensor(phys_std, dtype=torch.float32).clamp(min=1e-2))

    def norm_phys(self, phys: torch.Tensor) -> torch.Tensor:
        return ((phys - self.phys_mean) / self.phys_std).clamp(-4.0, 4.0) * 0.5

    @torch.no_grad()
    def encode_single_target(self, pc_h, st_h, task_id):
        zh = self.target_encoder(pc_h, st_h, task_id)
        return F.normalize(self.target_proj(zh), dim=-1) * self.fut_scale, zh

    @torch.no_grad()
    def encode_target_horizons(self, pc_list, state_list, task_id, return_zh: bool = False):
        feats, zhs = [], []
        for pc_h, st_h in zip(pc_list, state_list):
            fh, zh = self.encode_single_target(pc_h, st_h, task_id)
            feats.append(fh)
            if return_zh:
                zhs.append(zh)
        cat_f = torch.cat(feats, dim=1)
        return (cat_f, zhs) if return_zh else cat_f

    def _encode_obs(self, obs_tuple: tuple, task_id: torch.Tensor, dt_stride: torch.Tensor, use_wm: bool = True):
        pc, st = obs_tuple
        z_pol = self.encoder(pc, st, task_id)
        z_wm = self.wm_encoder(pc, st, task_id) if use_wm else None
        return z_pol, z_wm, pc, st
