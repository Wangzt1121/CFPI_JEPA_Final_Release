"""OC-CJAD v2: Object-Centric Counterfactual JEPA with Joint Action-Future Velocity Flow
and Feynman-Kac World-Model Steering.

Key architectural improvements over v1 (each targeting a verified v1 diagnostic bottleneck):
  1. Standardized 3D Geometry + State Normalization buffers (millimeter-accurate point patches
     + explicit public RGB object-centroid cues shared identically by all methods).
  2. Velocity-Prediction Rectified Flow (v = x_0 - eps) eliminating x0-prediction mean-blurring
     at high noise while preserving exact clean estimates x0_hat = x_tau + tau * v_hat.
  3. Slot-Pooled Bottleneck Dueling Counterfactual Ensemble Critic (1792 -> 256 bottleneck +
     Dropout 0.15 + LayerNorm) preventing overfitting on counterfactual value ranking.
  4. Stationary Two-Stage Decoupled-Gradient Training:
     - Stage 1 converges the 3D Object-Centric Counterfactual EMA-JEPA world model & critic
       on ALL multi-task + counterfactual trajectories (3,154 trajs).
     - Stage 2 freezes a dedicated `wm_encoder` + `world` + `target_encoder` snapshot so the
       future JEPA manifold is 100% stationary (zero moving-target drift, zero critic hacking),
       while `encoder` (warm-started from Stage 1) + `JAF-DiT` train cleanly with identical
       action update budget across all 4 modes.
  5. On-Manifold World-Model Discrepancy Feedback + Mid-ODE Feynman-Kac Steering (`M=1` & `M=8`).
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


class PointPatchObjectEncoderV2(nn.Module):
    """Normalized 3D Local Point-Patch + Public Color-Cue + Object-Slot Transformer."""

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

        # State normalization buffers (set from training dataset before training)
        self.register_buffer('state_mean', torch.zeros(state_dim))
        self.register_buffer('state_std', torch.ones(state_dim))

        # Per-point normalized features: xyz*4(3) + rgb(3) + rel_c*16(3) + rel_tcp*5(3) + rel_goal*5(3) = 15
        self.pt_mlp = nn.Sequential(
            nn.Linear(15, 96), nn.LayerNorm(96), nn.GELU(),
            nn.Linear(96, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.patch_proj = nn.Sequential(
            nn.Linear(256 + 9, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim),
        )
        # Public RGB-color object-cue summary (red/green/blue visible centroids + rel_tcp + rel_goal + visible flag)
        # Computed strictly from public XYZRGB cloud + public proprio/goal (identical for ALL methods!)
        self.cue_proj = nn.Sequential(
            nn.Linear(3 * 10, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.time_emb = nn.Parameter(torch.randn(1, hist_len, 1, dim) * 0.02)
        self.state_time_emb = nn.Parameter(torch.randn(1, hist_len, dim) * 0.02)
        self.cue_time_emb = nn.Parameter(torch.randn(1, hist_len, dim) * 0.02)
        self.task_emb = nn.Embedding(num_tasks, dim)
        self.slot_queries = nn.Parameter(torch.randn(1, num_slots, dim) * 0.02)
        self.blocks = nn.ModuleList([CrossSelfBlock(dim, heads=8) for _ in range(2)])
        self.out_norm = nn.LayerNorm(dim)

    def _extract_public_cues(self, xyz: torch.Tensor, rgb: torch.Tensor, tcp: torch.Tensor, goal: torch.Tensor):
        # Extract visible dominant R/G/B clusters strictly from public pointcloud RGB
        parts = []
        for ch in range(3):
            c_cur = rgb[..., ch]
            c_o1 = rgb[..., (ch + 1) % 3]
            c_o2 = rgb[..., (ch + 2) % 3]
            mask = ((c_cur > 0.25) & (c_cur > 1.25 * c_o1) & (c_cur > 1.25 * c_o2)).float()
            cnt = mask.sum(dim=1, keepdim=True)  # (BT, 1)
            vis = (cnt > 0.5).float()
            center = (xyz * mask.unsqueeze(-1)).sum(dim=1) / cnt.clamp(min=1.0)
            parts.append(torch.cat([
                center * 4.0 * vis,
                (center - tcp) * 5.0 * vis,
                (center - goal) * 5.0 * vis,
                vis,
            ], dim=-1))  # (BT, 10)
        return self.cue_proj(torch.cat(parts, dim=-1))  # (BT, D)

    def _tokenize_frame(self, pc: torch.Tensor, raw_state: torch.Tensor):
        BT, N, _ = pc.shape
        xyz = pc[..., :3]
        rgb = pc[..., 3:6]
        tcp = raw_state[:, self.tcp_slice[0]:self.tcp_slice[1]] if self.tcp_slice is not None else torch.zeros_like(xyz[:, 0])
        goal = raw_state[:, self.goal_slice[0]:self.goal_slice[1]] if self.goal_slice is not None else torch.zeros_like(xyz[:, 0])

        stride = max(N // self.num_patches, 1)
        idx_c = torch.arange(0, self.num_patches * stride, stride, device=pc.device) % N
        centers = xyz[:, idx_c]

        dist = torch.cdist(centers, xyz)
        nn_idx = dist.topk(self.k_nn, dim=-1, largest=False).indices
        flat_idx = nn_idx.reshape(BT, -1)
        grp_xyz = torch.gather(xyz, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).reshape(BT, self.num_patches, self.k_nn, 3)
        grp_rgb = torch.gather(rgb, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).reshape(BT, self.num_patches, self.k_nn, 3)

        rel_c = (grp_xyz - centers.unsqueeze(2)) * 16.0
        rel_tcp = (grp_xyz - tcp[:, None, None, :]) * 5.0
        rel_goal = (grp_xyz - goal[:, None, None, :]) * 5.0
        pt_in = torch.cat([grp_xyz * 4.0, grp_rgb, rel_c, rel_tcp, rel_goal], dim=-1)
        pt_feat = self.pt_mlp(pt_in)
        p_max = pt_feat.max(dim=2).values
        p_mean = pt_feat.mean(dim=2)
        c_geom = torch.cat([centers * 4.0, (centers - tcp[:, None, :]) * 5.0, (centers - goal[:, None, :]) * 5.0], dim=-1)
        patch_tok = self.patch_proj(torch.cat([p_max, p_mean, c_geom], dim=-1))
        cue_tok = self._extract_public_cues(xyz, rgb, tcp, goal)
        return patch_tok, cue_tok

    def forward(self, pc: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        B, T, N, C = pc.shape
        patches, cues = self._tokenize_frame(pc.reshape(B * T, N, C), state.reshape(B * T, -1))
        patches = patches.reshape(B, T, self.num_patches, self.dim) + self.time_emb[:, -T:]
        cues = cues.reshape(B, T, self.dim) + self.cue_time_emb[:, -T:]
        norm_state = (state - self.state_mean) / self.state_std.clamp(min=1e-3)
        s_tok = self.state_proj(norm_state) + self.state_time_emb[:, -T:]
        kv = torch.cat([patches.reshape(B, T * self.num_patches, self.dim), cues, s_tok], dim=1)

        t_emb = self.task_emb(task_id).unsqueeze(1)
        q = self.slot_queries.expand(B, -1, -1) + t_emb
        for blk in self.blocks:
            q = blk(q, kv)
        return self.out_norm(q)


class CounterfactualWorldModelV2(nn.Module):
    """Action-Conditioned World Predictor + Slot-Pooled Bottleneck Dueling Ensemble Critic."""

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

        # Slot-Pooled Bottleneck for JEPA (eliminates 1792-dim MLP overfitting!)
        if mode != 'direct':
            self.slot_enc = nn.Sequential(
                nn.Linear(2 * fut_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.15),
                nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU(),
            )
            # 2 horizons * (mean(64) + max(64)) = 256 dims (clean, regularized, slot-structured!)
            adv_feat_dim = dim + 256
        else:
            adv_feat_dim = dim + 4 * phys_dim

        self.state_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 5))
            for _ in range(ensemble_size)
        ])
        self.adv_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(adv_feat_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.15),
                nn.Linear(192, 96), nn.LayerNorm(96), nn.GELU(),
                nn.Linear(96, 5),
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
        B = z_t.shape[0]
        z_pool = z_t.mean(dim=1)
        if cur_repr is None:
            delta = fut_repr
        else:
            cur_rep = cur_repr.repeat(1, fut_repr.shape[1] // cur_repr.shape[1], 1) if cur_repr.shape[1] != fut_repr.shape[1] else cur_repr
            delta = fut_repr - cur_rep

        if self.mode != 'direct':
            # (B, 2*K, 2*fut_dim) -> slot bottleneck -> horizon-wise mean+max pool -> (B, 256)
            sf = self.slot_enc(torch.cat([fut_repr, delta], dim=-1))  # (B, 2*K, 64)
            s1, s2 = sf[:, :self.num_slots], sf[:, self.num_slots:]
            pooled = torch.cat([s1.mean(1), s1.max(1).values, s2.mean(1), s2.max(1).values], dim=-1)
            adv_in = torch.cat([z_pool, pooled], dim=-1)
        else:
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
        u = 1.0 * p_end + 0.3 * (0.5 * (p_g4 + p_g8)) + 0.6 * prog
        return u.mean(dim=1) - beta * u.std(dim=1, unbiased=False)


class JointActionFutureVelocityDiT(nn.Module):
    """Joint Action-Future Velocity-Prediction Rectified Flow DiT."""

    def __init__(self, dim: int = 256, num_slots: int = 6, action_dim: int = 4,
                 horizon: int = 8, fut_dim: int = 64, phys_dim: int = 12,
                 mode: str = 'jepa', depth: int = 4, heads: int = 8):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.action_dim = action_dim
        self.horizon = horizon
        self.fut_dim = fut_dim
        self.phys_dim = phys_dim
        self.mode = mode
        self.has_joint_future = mode in ('jepa', 'direct')
        self.num_fut_tokens = (2 * num_slots) if mode == 'jepa' else (2 if mode == 'direct' else 0)
        fut_in_dim = fut_dim if mode == 'jepa' else phys_dim

        self.act_in = nn.Linear(action_dim, dim)
        self.act_pos = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.act_vel_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, action_dim))

        if self.has_joint_future:
            self.fut_in = nn.Linear(fut_in_dim, dim)
            self.fut_pos = nn.Parameter(torch.randn(1, self.num_fut_tokens, dim) * 0.02)
            self.fut_vel_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, fut_in_dim))
            self.fb_proj = nn.Sequential(
                nn.Linear(2 * fut_in_dim + 5, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim)
            )
            self.fb_pos = nn.Parameter(torch.randn(1, self.num_fut_tokens, dim) * 0.02)

        self.tau_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.z_cond = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([AdaLNDiTBlock(dim, heads=heads) for _ in range(depth)])

    def forward(self, x_act: torch.Tensor, x_fut: torch.Tensor, tau: torch.Tensor,
                z_t: torch.Tensor, wm_fb: torch.Tensor = None, mask_future: bool = False):
        """Predict Rectified-Flow velocity v = (x_0 - eps) for action (and future tokens)."""
        B = x_act.shape[0]
        cond = self.tau_mlp(sinusoidal_embedding(tau * 100.0, self.dim)) + self.z_cond(z_t.mean(dim=1))

        a_tok = self.act_in(x_act) + self.act_pos
        if self.has_joint_future and x_fut is not None:
            f_tok = self.fut_in(x_fut) + self.fut_pos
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

        v_act = self.act_vel_out(x[:, :self.horizon])
        v_fut = self.fut_vel_out(x[:, self.horizon:]) if (self.has_joint_future and x_fut is not None) else None
        return v_act, v_fut


class OCCJADv2Policy(nn.Module):
    """Complete OC-CJAD v2 Policy with Stationary World-Model Snapshot & Feynman-Kac Steering."""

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

        self.register_buffer('phys_mean', torch.zeros(phys_dim))
        self.register_buffer('phys_std', torch.ones(phys_dim))

        self.encoder = PointPatchObjectEncoderV2(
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
            self.world = CounterfactualWorldModelV2(
                dim=dim, num_slots=num_slots, action_dim=action_dim,
                horizon=horizon, fut_dim=fut_dim, phys_dim=phys_dim, mode=mode
            )
            # Dedicated frozen world-model encoder snapshot populated after Stage 1!
            self.wm_encoder = copy.deepcopy(self.encoder)
            for p in self.wm_encoder.parameters():
                p.requires_grad_(False)
            self.wm_frozen = False
        else:
            self.world = None
            self.wm_encoder = None
            self.wm_frozen = False

        self.dit = JointActionFutureVelocityDiT(
            dim=dim, num_slots=num_slots, action_dim=action_dim,
            horizon=horizon, fut_dim=fut_dim, phys_dim=phys_dim,
            mode=mode, depth=depth
        )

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
    def update_ema(self, decay: float = 0.995):
        if self.target_encoder is None:
            return
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)
        for p_o, p_t in zip(self.slot_to_fut.parameters(), self.target_proj.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)

    @torch.no_grad()
    def freeze_world_snapshot(self):
        """Snapshot & freeze Stage-1 world model + wm_encoder so Stage-2 JAF-DiT targets are stationary."""
        if self.world is None:
            return
        self.wm_encoder.load_state_dict(self.encoder.state_dict())
        for m in (self.wm_encoder, self.world, self.slot_to_fut, self.cur_phys_head):
            for p in m.parameters():
                p.requires_grad_(False)
        self.wm_frozen = True

    def current_fut_repr(self, z_wm: torch.Tensor) -> torch.Tensor:
        if self.mode == 'direct':
            return self.cur_phys_head(z_wm.mean(dim=1)).unsqueeze(1)
        return F.normalize(self.slot_to_fut(z_wm), dim=-1) * self.fut_scale

    @torch.no_grad()
    def encode_target_future(self, pc_f4, state_f4, pc_f8, state_f8, task_id):
        z4 = self.target_encoder(pc_f4, state_f4, task_id)
        z8 = self.target_encoder(pc_f8, state_f8, task_id)
        f4 = F.normalize(self.target_proj(z4), dim=-1) * self.fut_scale
        f8 = F.normalize(self.target_proj(z8), dim=-1) * self.fut_scale
        return torch.cat([f4, f8], dim=1)

    def build_wm_feedback(self, z_wm: torch.Tensor, act_est: torch.Tensor, fut_est: torch.Tensor):
        f_jepa, f_phys, _ = self.world.predict(z_wm, act_est)
        realized = f_jepa if self.mode == 'jepa' else f_phys
        cur_r = self.current_fut_repr(z_wm)
        v_preds, _ = self.world.value(z_wm, realized, cur_r)
        v_mean = v_preds.mean(dim=1)
        diff = realized - fut_est
        v_exp = v_mean.unsqueeze(1).expand(-1, realized.shape[1], -1)
        return torch.cat([realized, diff, v_exp], dim=-1), realized, v_preds

    @torch.no_grad()
    def sample_actions(self, pc: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor,
                       *, steps: int = 12, num_particles: int = 1, mask_jepa: bool = False,
                       lcb_beta: float = 0.5, cons_weight: float = 0.25, fk_temp: float = 3.0,
                       generator: torch.Generator = None):
        """Velocity-Flow Co-Denoising with Iterative CF-JEPA Feedback & Mid-ODE Feynman-Kac Steering."""
        B = pc.shape[0]
        device = pc.device
        z_pol = self.encoder(pc, state, task_id)
        use_joint = self.dit.has_joint_future
        use_wm = use_joint and (not mask_jepa) and (self.world is not None)

        z_wm = self.wm_encoder(pc, state, task_id) if use_wm else None
        cur_r = self.current_fut_repr(z_wm) if use_wm else None

        M = num_particles
        z_pol_e = z_pol.repeat_interleave(M, dim=0)
        z_wm_e = z_wm.repeat_interleave(M, dim=0) if use_wm else None
        cur_e = cur_r.repeat_interleave(M, dim=0) if use_wm else None
        BM = B * M

        x_act = torch.randn((BM, self.horizon, self.action_dim), device=device, generator=generator)
        if use_joint:
            f_shape = (BM, self.dit.num_fut_tokens, self.fut_dim if self.mode == 'jepa' else self.phys_dim)
            x_fut = torch.zeros(f_shape, device=device) if mask_jepa else torch.randn(f_shape, device=device, generator=generator)
        else:
            x_fut = None

        taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
        dt = 1.0 / steps
        wm_fb = None
        fk_step = steps // 2  # Mid-ODE Feynman-Kac resampling at tau = 0.5

        for i in range(steps):
            tau_c = taus[i]
            tau_vec = tau_c.expand(BM)
            v_act, v_fut = self.dit(x_act, x_fut, tau_vec, z_pol_e, wm_fb=wm_fb, mask_future=mask_jepa)

            # Exact clean estimate at current flow time tau_c
            a0_est = (x_act + tau_c * v_act).clamp(-1.0, 1.0)
            f0_est = (x_fut + tau_c * v_fut) if use_joint else None
            if use_joint and self.mode == 'jepa' and (not mask_jepa):
                f0_est = F.normalize(f0_est, dim=-1) * self.fut_scale

            # Euler velocity integration step: x_{t - dt} = x_t + dt * v
            x_act = x_act + dt * v_act
            if use_joint:
                x_fut = torch.zeros_like(x_fut) if mask_jepa else (x_fut + dt * v_fut)

            # On-manifold World-Model feedback ONLY once flow estimate is clean enough (tau <= 0.65)
            if use_wm and float(taus[i + 1]) <= 0.68 and i < steps - 1:
                wm_fb, realized, v_preds = self.build_wm_feedback(z_wm_e, a0_est, f0_est)
                # Mid-ODE Feynman-Kac particle steering for M > 1
                if M > 1 and i == fk_step:
                    lcb = self.world.score_from_preds(v_preds, beta=lcb_beta)
                    cons_err = (realized - f0_est).pow(2).mean(dim=(1, 2))
                    pot = (lcb - cons_weight * cons_err).reshape(B, M)
                    # Deterministic top-half elite duplication (zero-variance SMC resampling!)
                    top_k = max(M // 2, 1)
                    elite = pot.topk(top_k, dim=1).indices  # (B, M/2)
                    gather_idx = elite.repeat(1, (M + top_k - 1) // top_k)[:, :M]  # (B, M)
                    flat_g = (torch.arange(B, device=device)[:, None] * M + gather_idx).reshape(-1)
                    x_act = x_act[flat_g]
                    x_fut = x_fut[flat_g]
                    wm_fb = wm_fb[flat_g]
                    # Tiny Langevin rejuvenation noise proportional to remaining tau so duplicates diversify!
                    rejuv = 0.08 * float(taus[i + 1])
                    x_act = x_act + rejuv * torch.randn(x_act.shape, device=device, generator=generator)
                    x_fut = x_fut + rejuv * torch.randn(x_fut.shape, device=device, generator=generator)
            else:
                wm_fb = None

        final_act = x_act.clamp(-1.0, 1.0)
        info = {}

        if M == 1:
            return final_act, info

        if use_wm:
            f_jepa, f_phys, _ = self.world.predict(z_wm_e, final_act)
            realized = f_jepa if self.mode == 'jepa' else f_phys
            f_final = F.normalize(x_fut, dim=-1) * self.fut_scale if self.mode == 'jepa' else x_fut
            v_preds, _ = self.world.value(z_wm_e, realized, cur_e)
            lcb = self.world.score_from_preds(v_preds, beta=lcb_beta)
            cons_err = (realized - f_final).pow(2).mean(dim=(1, 2))
            energy = lcb - cons_weight * cons_err
            best_idx = energy.reshape(B, M).argmax(dim=1)
            acts_3d = final_act.reshape(B, M, self.horizon, self.action_dim)
            return acts_3d[torch.arange(B, device=device), best_idx], info
        else:
            return final_act.reshape(B, M, self.horizon, self.action_dim)[:, 0], info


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
