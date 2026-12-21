"""OC-CJAD: Object-Centric Counterfactual JEPA with Joint Action-Future Diffusion.

Unified architecture supporting five strictly matched experimental modes under identical
encoder capacity, DiT backbone, observation inputs, and control horizon:
  - 'action':     Action-only Flow-Matching DiT (expert/successful actions only)
  - 'aux':        Action DiT + standard auxiliary future-latent regression on encoder
  - 'direct':     Explicit physical future predictor + Joint Action-Physics Co-Diffusion
  - 'jepa':       Full OC-CJAD (3D Object-Centric EMA-JEPA + Counterfactual World Model
                  + Dueling Counterfactual Advantage Critic + Joint Action-Future Co-Diffusion
                  + Iterative World Feedback + Conservative LCB Energy)
  - Same-weight 'jepa_masked': Identical 'jepa' checkpoint with future JEPA tokens,
                  world-model feedback, and JEPA energy disabled at inference.

All online inference uses ONLY public observations (T_o-frame 3D XYZRGB point cloud +
proprioception + visible goal + previous action). Privileged simulator state is used
strictly as offline training supervision.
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


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1))
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2)
        self.w3 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class CrossSelfBlock(nn.Module):
    """Object-slot cross-attention to 3D point patches + inter-slot self-attention."""

    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 2.5, dropout: float = 0.05):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_s = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_m = nn.LayerNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio), dropout=dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn, kvn = self.norm_q(q), self.norm_kv(kv)
        q = q + self.cross(qn, kvn, kvn, need_weights=False)[0]
        sn = self.norm_s(q)
        q = q + self.self_attn(sn, sn, sn, need_weights=False)[0]
        q = q + self.mlp(self.norm_m(q))
        return q


class AdaLNDiTBlock(nn.Module):
    """Diffusion Transformer block with AdaLN-Zero + cross-attention to object slots & WM feedback."""

    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 3.0, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_ctx = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio), dropout=dropout)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, cond: torch.Tensor,
                attn_mask: torch.Tensor = None, key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada(cond).chunk(9, dim=-1)
        h = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        x = x + g1.unsqueeze(1) * self.self_attn(h, h, h, attn_mask=attn_mask, need_weights=False)[0]
        h = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        x = x + g2.unsqueeze(1) * self.cross_attn(
            h, self.norm_ctx(ctx), self.norm_ctx(ctx),
            key_padding_mask=key_padding_mask, need_weights=False
        )[0]
        h = self.norm3(x) * (1.0 + sc3.unsqueeze(1)) + s3.unsqueeze(1)
        x = x + g3.unsqueeze(1) * self.mlp(h)
        return x


class PointPatchObjectEncoder(nn.Module):
    """3D Local Point-Patch Tokenizer + Multi-Frame Object-Centric Slot Transformer.

    Converts T_o frames of (N=512, 6) XYZRGB point clouds + proprioception/goal/prev_action
    into K object-centric spatiotemporal latent tokens Z_t in R^{B x K x D}.
    """

    def __init__(self, state_dim: int = 32, dim: int = 256, num_slots: int = 6,
                 num_patches: int = 32, k_nn: int = 16, hist_len: int = 4,
                 tcp_slice=(18, 21), goal_slice=(25, 28), num_tasks: int = 4):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.num_patches = num_patches
        self.k_nn = k_nn
        self.hist_len = hist_len
        self.tcp_slice = tcp_slice
        self.goal_slice = goal_slice

        # Per-point features: xyz(3) + rgb(3) + rel_center(3) + rel_tcp(3) + rel_goal(3) = 15
        self.pt_mlp = nn.Sequential(
            nn.Linear(15, 96), nn.LayerNorm(96), nn.GELU(),
            nn.Linear(96, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.patch_proj = nn.Sequential(
            nn.Linear(256 + 9, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.time_emb = nn.Parameter(torch.randn(1, hist_len, 1, dim) * 0.02)
        self.state_time_emb = nn.Parameter(torch.randn(1, hist_len, dim) * 0.02)
        self.task_emb = nn.Embedding(num_tasks, dim)
        self.slot_queries = nn.Parameter(torch.randn(1, num_slots, dim) * 0.02)
        self.blocks = nn.ModuleList([CrossSelfBlock(dim, heads=8) for _ in range(2)])
        self.out_norm = nn.LayerNorm(dim)

    def _tokenize_frame(self, pc: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        BT, N, _ = pc.shape
        xyz = pc[..., :3]
        rgb = pc[..., 3:6]
        tcp = state[:, self.tcp_slice[0]:self.tcp_slice[1]] if self.tcp_slice is not None else torch.zeros_like(xyz[:, 0])
        goal = state[:, self.goal_slice[0]:self.goal_slice[1]] if self.goal_slice is not None else torch.zeros_like(xyz[:, 0])

        stride = max(N // self.num_patches, 1)
        idx_c = torch.arange(0, self.num_patches * stride, stride, device=pc.device) % N
        centers = xyz[:, idx_c]

        dist = torch.cdist(centers, xyz)
        nn_idx = dist.topk(self.k_nn, dim=-1, largest=False).indices
        flat_idx = nn_idx.reshape(BT, -1)
        grp_xyz = torch.gather(xyz, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).reshape(BT, self.num_patches, self.k_nn, 3)
        grp_rgb = torch.gather(rgb, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).reshape(BT, self.num_patches, self.k_nn, 3)

        rel_c = grp_xyz - centers.unsqueeze(2)
        rel_tcp = grp_xyz - tcp[:, None, None, :]
        rel_goal = grp_xyz - goal[:, None, None, :]
        pt_in = torch.cat([grp_xyz, grp_rgb, rel_c, rel_tcp, rel_goal], dim=-1)
        pt_feat = self.pt_mlp(pt_in)
        p_max = pt_feat.max(dim=2).values
        p_mean = pt_feat.mean(dim=2)
        c_geom = torch.cat([centers, centers - tcp[:, None, :], centers - goal[:, None, :]], dim=-1)
        return self.patch_proj(torch.cat([p_max, p_mean, c_geom], dim=-1))

    def forward(self, pc: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        B, T, N, C = pc.shape
        patches = self._tokenize_frame(pc.reshape(B * T, N, C), state.reshape(B * T, -1))
        patches = patches.reshape(B, T, self.num_patches, self.dim)
        patches = patches + self.time_emb[:, -T:]
        s_tok = self.state_proj(state) + self.state_time_emb[:, -T:]
        kv = torch.cat([patches.reshape(B, T * self.num_patches, self.dim), s_tok], dim=1)

        t_emb = self.task_emb(task_id).unsqueeze(1)
        q = self.slot_queries.expand(B, -1, -1) + t_emb
        for blk in self.blocks:
            q = blk(q, kv)
        return self.out_norm(q)


class CounterfactualWorldModel(nn.Module):
    """Action-Conditioned Object-Centric JEPA Predictor + Dueling Counterfactual Ensemble Critic.

    Predicts future object-centric JEPA tokens scaled to RMS=0.5 per coordinate (matching
    [-1, 1] action SNR for joint Flow Matching), plus a Dueling Counterfactual Ensemble Critic
    V(Z_t, F_fut) = V_state(Z_t) + A_fut(Z_t, F_fut, F_fut - F_cur) so same-state counterfactual
    ranking gradients flow 100% through the action-conditioned future transition.
    """

    def __init__(self, dim: int = 256, num_slots: int = 6, action_dim: int = 4,
                 horizon: int = 8, fut_dim: int = 64, phys_dim: int = 12,
                 mode: str = 'jepa', ensemble_size: int = 3):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.horizon = horizon
        self.fut_dim = fut_dim
        self.fut_scale = 0.5 * math.sqrt(fut_dim)
        self.phys_dim = phys_dim
        self.mode = mode
        self.ensemble_size = ensemble_size

        self.act_embed = nn.Sequential(nn.Linear(action_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.act_pos = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.fut_queries = nn.Parameter(torch.randn(1, 2 * num_slots, dim) * 0.02)
        self.act_summary = nn.Sequential(nn.Linear(horizon * action_dim, dim), nn.GELU(), nn.Linear(dim, dim))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 3, dropout=0.05,
            activation='gelu', batch_first=True, norm_first=True
        )
        self.predictor = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.fut_norm = nn.LayerNorm(dim)
        self.jepa_head = nn.Linear(dim, fut_dim)
        self.phys_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, phys_dim))

        # Dueling Ensemble Critics: state baseline V_state(Z_t) + future-transition advantage A_fut(Z_t, fut, delta_fut)
        fut_flat = (2 * num_slots * fut_dim) if mode != 'direct' else (2 * phys_dim)
        self.state_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, 5))
            for _ in range(ensemble_size)
        ])
        self.adv_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim + 2 * fut_flat, dim), nn.LayerNorm(dim), nn.GELU(),
                nn.Linear(dim, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(),
                nn.Linear(dim // 2, 5),  # [end_logit, grasp4_logit, grasp8_logit, prog4, prog8]
            )
            for _ in range(ensemble_size)
        ])

    def predict(self, z_t: torch.Tensor, actions: torch.Tensor):
        B = z_t.shape[0]
        a_tok = self.act_embed(actions) + self.act_pos
        a_ctx = self.act_summary(actions.reshape(B, -1)).unsqueeze(1)
        fq = self.fut_queries.expand(B, -1, -1) + a_ctx
        seq = torch.cat([z_t, a_tok, fq], dim=1)
        out = self.predictor(seq)
        f_hidden = self.fut_norm(out[:, -2 * self.num_slots:])

        f_jepa = F.normalize(self.jepa_head(f_hidden), dim=-1) * self.fut_scale
        f_h1 = f_hidden[:, :self.num_slots].mean(dim=1)
        f_h2 = f_hidden[:, self.num_slots:].mean(dim=1)
        f_phys = torch.stack([self.phys_head(f_h1), self.phys_head(f_h2)], dim=1)
        return f_jepa, f_phys, f_hidden

    def value(self, z_t: torch.Tensor, fut_repr: torch.Tensor, cur_repr: torch.Tensor = None):
        """Return dueling ensemble predictions (B, E, 5) and pure advantage (B, E, 5)."""
        B = z_t.shape[0]
        z_pool = z_t.mean(dim=1)
        if cur_repr is None:
            delta = fut_repr
        else:
            if cur_repr.shape[1] != fut_repr.shape[1]:
                cur_rep = cur_repr.repeat(1, fut_repr.shape[1] // cur_repr.shape[1], 1)
            else:
                cur_rep = cur_repr
            delta = fut_repr - cur_rep
        adv_in = torch.cat([z_pool, fut_repr.reshape(B, -1), delta.reshape(B, -1)], dim=-1)
        v_s = torch.stack([h(z_pool) for h in self.state_heads], dim=1)
        a_f = torch.stack([h(adv_in) for h in self.adv_heads], dim=1)
        return v_s + a_f, a_f

    @staticmethod
    def score_from_preds(preds: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
        p_end = torch.sigmoid(preds[..., 0])
        p_g4 = torch.sigmoid(preds[..., 1])
        p_g8 = torch.sigmoid(preds[..., 2])
        prog = 0.5 * (preds[..., 3] + preds[..., 4])
        u = 1.0 * p_end + 0.25 * (0.5 * (p_g4 + p_g8)) + 0.6 * prog
        return u.mean(dim=1) - beta * u.std(dim=1, unbiased=False)


class JointActionFutureDiT(nn.Module):
    """Joint Action-Future Flow-Matching Diffusion Transformer (JAF-DiT)."""

    def __init__(self, dim: int = 256, num_slots: int = 6, action_dim: int = 4,
                 horizon: int = 8, fut_dim: int = 64, phys_dim: int = 12,
                 mode: str = 'jepa', depth: int = 4, heads: int = 8):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.action_dim = action_dim
        self.horizon = horizon
        self.fut_dim = fut_dim
        self.fut_scale = 0.5 * math.sqrt(fut_dim)
        self.phys_dim = phys_dim
        self.mode = mode
        self.has_joint_future = mode in ('jepa', 'direct')
        self.num_fut_tokens = (2 * num_slots) if mode == 'jepa' else (2 if mode == 'direct' else 0)
        fut_in_dim = fut_dim if mode == 'jepa' else phys_dim

        self.act_in = nn.Linear(action_dim, dim)
        self.act_pos = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.act_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, action_dim))

        if self.has_joint_future:
            self.fut_in = nn.Linear(fut_in_dim, dim)
            self.fut_pos = nn.Parameter(torch.randn(1, self.num_fut_tokens, dim) * 0.02)
            self.fut_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, fut_in_dim))
            self.fb_proj = nn.Sequential(
                nn.Linear(2 * fut_in_dim + 5, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim)
            )
            self.fb_pos = nn.Parameter(torch.randn(1, self.num_fut_tokens, dim) * 0.02)

        self.tau_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.z_cond = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([AdaLNDiTBlock(dim, heads=heads) for _ in range(depth)])

    def forward(self, noisy_act: torch.Tensor, noisy_fut: torch.Tensor, tau: torch.Tensor,
                z_t: torch.Tensor, wm_fb: torch.Tensor = None, mask_future: bool = False):
        B = noisy_act.shape[0]
        cond = self.tau_mlp(sinusoidal_embedding(tau * 100.0, self.dim)) + self.z_cond(z_t.mean(dim=1))

        a_tok = self.act_in(noisy_act) + self.act_pos
        if self.has_joint_future and noisy_fut is not None:
            f_tok = self.fut_in(noisy_fut) + self.fut_pos
            if mask_future:
                f_tok = torch.zeros_like(f_tok)
            x = torch.cat([a_tok, f_tok], dim=1)
        else:
            x = a_tok

        attn_mask = None
        if self.has_joint_future and mask_future:
            L = x.shape[1]
            attn_mask = torch.zeros((L, L), device=x.device, dtype=torch.bool)
            attn_mask[:self.horizon, self.horizon:] = True

        key_pad = None
        if self.has_joint_future and wm_fb is not None:
            fb_tok = self.fb_proj(wm_fb) + self.fb_pos
            ctx = torch.cat([z_t, fb_tok], dim=1)
            if mask_future:
                key_pad = torch.zeros((B, ctx.shape[1]), device=x.device, dtype=torch.bool)
                key_pad[:, z_t.shape[1]:] = True
        else:
            ctx = z_t

        for blk in self.blocks:
            x = blk(x, ctx, cond, attn_mask=attn_mask, key_padding_mask=key_pad)

        pred_act = torch.tanh(self.act_out(x[:, :self.horizon]))
        pred_fut = None
        if self.has_joint_future and noisy_fut is not None:
            pred_fut = self.fut_out(x[:, self.horizon:])
            if self.mode == 'jepa':
                pred_fut = F.normalize(pred_fut, dim=-1) * self.fut_scale
        return pred_act, pred_fut


class OCCJADPolicy(nn.Module):
    """Complete Object-Centric Counterfactual JEPA + Joint Action-Future Diffusion Policy."""

    def __init__(self, mode: str = 'jepa', state_dim: int = 32, action_dim: int = 4,
                 dim: int = 256, num_slots: int = 6, horizon: int = 8, fut_dim: int = 64,
                 phys_dim: int = 12, hist_len: int = 4, depth: int = 4,
                 tcp_slice=(18, 21), goal_slice=(25, 28), num_tasks: int = 4):
        super().__init__()
        assert mode in ('action', 'aux', 'direct', 'jepa')
        self.mode = mode
        self.dim = dim
        self.num_slots = num_slots
        self.action_dim = action_dim
        self.horizon = horizon
        self.fut_dim = fut_dim
        self.fut_scale = 0.5 * math.sqrt(fut_dim)
        self.phys_dim = phys_dim
        self.hist_len = hist_len

        self.encoder = PointPatchObjectEncoder(
            state_dim=state_dim, dim=dim, num_slots=num_slots,
            hist_len=hist_len, tcp_slice=tcp_slice, goal_slice=goal_slice, num_tasks=num_tasks
        )
        self.slot_to_fut = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, fut_dim))
        self.cur_phys_head = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, phys_dim))

        if mode in ('jepa', 'aux'):
            self.target_encoder = copy.deepcopy(self.encoder)
            self.target_proj = copy.deepcopy(self.slot_to_fut)
            for p in list(self.target_encoder.parameters()) + list(self.target_proj.parameters()):
                p.requires_grad_(False)
        else:
            self.target_encoder = None
            self.target_proj = None

        if mode in ('jepa', 'direct', 'aux'):
            self.world = CounterfactualWorldModel(
                dim=dim, num_slots=num_slots, action_dim=action_dim,
                horizon=horizon, fut_dim=fut_dim, phys_dim=phys_dim, mode=mode
            )
        else:
            self.world = None

        self.dit = JointActionFutureDiT(
            dim=dim, num_slots=num_slots, action_dim=action_dim,
            horizon=horizon, fut_dim=fut_dim, phys_dim=phys_dim,
            mode=mode, depth=depth
        )

    @torch.no_grad()
    def update_ema(self, decay: float = 0.996):
        if self.target_encoder is None:
            return
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)
        for p_o, p_t in zip(self.slot_to_fut.parameters(), self.target_proj.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)

    def current_fut_repr(self, z_t: torch.Tensor) -> torch.Tensor:
        if self.mode == 'direct':
            return self.cur_phys_head(z_t.mean(dim=1)).unsqueeze(1)  # (B, 1, phys_dim)
        return F.normalize(self.slot_to_fut(z_t), dim=-1) * self.fut_scale  # (B, K, fut_dim)

    @torch.no_grad()
    def encode_target_future(self, pc_f4, state_f4, pc_f8, state_f8, task_id):
        z4 = self.target_encoder(pc_f4, state_f4, task_id)
        z8 = self.target_encoder(pc_f8, state_f8, task_id)
        f4 = F.normalize(self.target_proj(z4), dim=-1) * self.fut_scale
        f8 = F.normalize(self.target_proj(z8), dim=-1) * self.fut_scale
        return torch.cat([f4, f8], dim=1)

    def build_wm_feedback(self, z_t: torch.Tensor, pred_act: torch.Tensor, pred_fut: torch.Tensor):
        f_jepa, f_phys, _ = self.world.predict(z_t, pred_act)
        realized = f_jepa if self.mode == 'jepa' else f_phys
        cur_r = self.current_fut_repr(z_t).detach()
        v_preds, _ = self.world.value(z_t, realized, cur_r)
        v_mean = v_preds.mean(dim=1)
        diff = realized - pred_fut
        v_exp = v_mean.unsqueeze(1).expand(-1, realized.shape[1], -1)
        return torch.cat([realized, diff, v_exp], dim=-1), realized, v_preds

    @torch.no_grad()
    def sample_actions(self, pc: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor,
                       *, steps: int = 10, num_particles: int = 1, mask_jepa: bool = False,
                       lcb_beta: float = 0.5, cons_weight: float = 0.25,
                       generator: torch.Generator = None, deterministic_single: bool = False):
        B = pc.shape[0]
        device = pc.device
        z_t = self.encoder(pc, state, task_id)
        cur_r = self.current_fut_repr(z_t) if self.world is not None else None

        M = num_particles
        z_exp = z_t.repeat_interleave(M, dim=0)
        cur_exp = cur_r.repeat_interleave(M, dim=0) if cur_r is not None else None
        BM = B * M

        if deterministic_single and M == 1:
            x_act = torch.zeros((BM, self.horizon, self.action_dim), device=device)
        else:
            x_act = torch.randn((BM, self.horizon, self.action_dim), device=device, generator=generator)

        use_joint = self.dit.has_joint_future
        if use_joint:
            f_shape = (BM, self.dit.num_fut_tokens, self.fut_dim if self.mode == 'jepa' else self.phys_dim)
            if mask_jepa or (deterministic_single and M == 1):
                x_fut = torch.zeros(f_shape, device=device)
            else:
                x_fut = torch.randn(f_shape, device=device, generator=generator)
        else:
            x_fut = None

        taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
        wm_fb = None
        pred_act = torch.zeros_like(x_act)
        pred_fut = x_fut

        for i in range(steps):
            tau_cur = taus[i].expand(BM)
            tau_next = taus[i + 1]
            pred_act, pred_fut = self.dit(x_act, x_fut, tau_cur, z_exp, wm_fb=wm_fb, mask_future=mask_jepa)

            if use_joint and (not mask_jepa) and i < steps - 1:
                wm_fb, _, _ = self.build_wm_feedback(z_exp, pred_act, pred_fut)
            else:
                wm_fb = None

            if i < steps - 1:
                t_c = taus[i].clamp(min=1e-4)
                eps_act = (x_act - (1.0 - t_c) * pred_act) / t_c
                x_act = (1.0 - tau_next) * pred_act + tau_next * eps_act
                if use_joint:
                    if mask_jepa:
                        x_fut = torch.zeros_like(x_fut)
                    else:
                        eps_fut = (x_fut - (1.0 - t_c) * pred_fut) / t_c
                        x_fut = (1.0 - tau_next) * pred_fut + tau_next * eps_fut

        pred_act = pred_act.clamp(-1.0, 1.0)
        info = {}

        if M == 1:
            return pred_act, info

        if use_joint and (not mask_jepa) and self.world is not None:
            f_jepa, f_phys, _ = self.world.predict(z_exp, pred_act)
            realized = f_jepa if self.mode == 'jepa' else f_phys
            v_preds, _ = self.world.value(z_exp, realized, cur_exp)
            lcb = self.world.score_from_preds(v_preds, beta=lcb_beta)
            cons_err = (realized - pred_fut).pow(2).mean(dim=(1, 2))
            energy = lcb - cons_weight * cons_err
            best_idx = energy.reshape(B, M).argmax(dim=1)
            acts_3d = pred_act.reshape(B, M, self.horizon, self.action_dim)
            best_act = acts_3d[torch.arange(B, device=device), best_idx]
            info['lcb_best'] = lcb.reshape(B, M)[torch.arange(B, device=device), best_idx]
            info['cons_best'] = cons_err.reshape(B, M)[torch.arange(B, device=device), best_idx]
            return best_act, info
        else:
            acts_3d = pred_act.reshape(B, M, self.horizon, self.action_dim)
            return acts_3d[:, 0], info


def vicreg_loss(z: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    B, K, D = z.shape
    flat = z.reshape(B * K, D)
    std = torch.sqrt(flat.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(gamma - std).mean()
    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / max(flat.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / D
    return var_loss + 0.04 * cov_loss
