"""OC-CJAD v5: Multi-View Contact-Aware Object-Centric Counterfactual JEPA-Diffusion
+ Competitive Published Baseline DP3-MultiView (Ze et al., RSS 2024).

Major breakthroughs over v4:
  1. MultiViewContactSlotEncoderV5 (1,536 world-frame 3-view points: 512 head + 512 left-wrist
     + 512 right-wrist -> 96 multi-view local kNN geometric patches -> K=10 Object & Contact Slots):
     - Eliminates head-camera occlusion during bimanual handover, dual-block stacking, and shoe placement.
     - Injects 100% public forward-kinematics Left & Right TCP 3D relative vectors + Gaussian contact
       proximity kernels exp(-||p - tcp||^2 / 0.05^2) into EVERY 3D point!
     - Supports Asymmetric View-Masking during JEPA Stage-1 online encoding (online encoder sees
       occluded/dropped wrist view while EMA target sees all 3 clean views -> true 3D permanence!).
  2. ContactCFWorldModelV5 (3-Horizon 30/60/120-tick Multi-View Counterfactual EMA-JEPA):
     - Predicts 30 future multi-view contact-object slots + training-only 24-d dual-object &
       fingertip-offset grounding + 5-head Dueling Ensemble Critic.
  3. BidirectionalJAFDiTV5 (dim=384, depth=6, Dual-Gate Residual Injection):
     - Clean Action Stream (100% identical capacity to Action-only DiT) + Parallel Future-JEPA Stream
       with separate active-init gates (`gate_fut=0.08`, `gate_wm=0.08`) for imagined future tokens
       and frozen World-Model discrepancy feedback + Counterfactual Outcome Conditioning (y=1 vs y=0).
  4. Native Risk-Adaptive AdaCF-FK (M=1, 8, 16) + Published External Baseline DP3MultiViewPolicy
     (Multi-View PointNet + 1D FiLM Conditional U-Net, Ze et al., RSS 2024).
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

from oc_cjad_v2 import CrossSelfBlock, SwiGLU, sinusoidal_embedding, vicreg_loss


class MultiViewContactSlotEncoderV5(nn.Module):
    """3-View World-Frame Local kNN Geometric + Bimanual Contact-Proximity Object-Slot Encoder."""

    def __init__(self, state_dim: int = 46, dim: int = 384, num_slots: int = 10,
                 patches_per_view: int = 32, k_nn: int = 16, hist_len: int = 4,
                 left_tcp_slice=(28, 31), right_tcp_slice=(35, 38), num_tasks: int = 8):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.patches_per_view = patches_per_view
        self.num_patches = 3 * patches_per_view  # 96 patches: 32 head + 32 left-wrist + 32 right-wrist
        self.k_nn = k_nn
        self.hist_len = hist_len
        self.left_tcp_slice = left_tcp_slice
        self.right_tcp_slice = right_tcp_slice

        self.register_buffer('state_mean', torch.zeros(state_dim))
        self.register_buffer('state_std', torch.ones(state_dim))

        # Per-point features (24 dims):
        # xyz*3(3) + rgb(3) + sat(1) + rel_c*16(3) + rgb_diff(3) +
        # rel_ltcp*6(3) + rel_rtcp*6(3) + prox_l(1) + prox_r(1) + view_onehot(3) = 24
        self.pt_mlp = nn.Sequential(
            nn.Linear(24, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 160), nn.LayerNorm(160), nn.GELU(),
        )
        # Patch descriptor: max(160) + mean(160) + center_geom(9) + local_std(3) + mean_rgb(3) + mean_prox(2) + view_oh(3) = 340
        self.patch_proj = nn.Sequential(
            nn.Linear(340, dim), nn.LayerNorm(dim), nn.GELU(),
            nn.Linear(dim, dim),
        )
        # 6 public cues (R, G, B, Yellow/Orange, Left-Contact <8cm, Right-Contact <8cm) x 13 dims = 78
        self.cue_proj = nn.Sequential(
            nn.Linear(6 * 13, dim), nn.LayerNorm(dim), nn.GELU(),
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

    def _extract_public_cues(self, xyz: torch.Tensor, rgb: torch.Tensor,
                             ltcp: torch.Tensor, rtcp: torch.Tensor):
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        sat = rgb.max(dim=-1).values - rgb.min(dim=-1).values
        d_l = (xyz - ltcp.unsqueeze(1)).norm(dim=-1)
        d_r = (xyz - rtcp.unsqueeze(1)).norm(dim=-1)
        masks = [
            ((r > 0.25) & (r > 1.25 * g) & (r > 1.25 * b)).float(),
            ((g > 0.25) & (g > 1.20 * r) & (g > 1.20 * b)).float(),
            ((b > 0.25) & (b > 1.20 * r) & (b > 1.20 * g)).float(),
            ((r > 0.35) & (g > 0.28) & (b < 0.25) & (sat > 0.20)).float(),
            ((d_l < 0.09) & (d_l > 0.005)).float(),   # Left fingertip local contact cloud
            ((d_r < 0.09) & (d_r > 0.005)).float(),   # Right fingertip local contact cloud
        ]
        parts = []
        for mask in masks:
            cnt = mask.sum(dim=1, keepdim=True)
            vis = (cnt > 0.5).float()
            w = mask.unsqueeze(-1)
            center = (xyz * w).sum(dim=1) / cnt.clamp(min=1.0)
            var = (((xyz - center.unsqueeze(1)) ** 2) * w).sum(dim=1) / cnt.clamp(min=1.0)
            std = var.clamp(min=1e-6).sqrt() * 10.0 * vis
            parts.append(torch.cat([
                center * 3.0 * vis,
                (center - ltcp) * 6.0 * vis,
                (center - rtcp) * 6.0 * vis,
                std,
                vis,
            ], dim=-1))  # (BT, 13)
        return self.cue_proj(torch.cat(parts, dim=-1))

    def _select_multiview_centers(self, xyz: torch.Tensor, rgb: torch.Tensor,
                                  ltcp: torch.Tensor, rtcp: torch.Tensor):
        """Select 32 patches per view (head: chroma+strat, left-wrist: near-L+strat, right-wrist: near-R+strat)."""
        BT, N, _ = xyz.shape
        n_v = N // 3
        P = self.patches_per_view
        p_sal = P // 2
        p_uni = P - p_sal
        idx_list = []

        # View 0 (Head): 16 chromatic salient + 16 stratified
        sat0 = rgb[:, :n_v].max(dim=-1).values - rgb[:, :n_v].min(dim=-1).values
        top0 = min(p_sal * 4, n_v)
        sal0 = sat0.topk(top0, dim=1).indices[:, ::max(top0 // p_sal, 1)][:, :p_sal]
        st0 = max(n_v // p_uni, 1)
        uni0 = (torch.arange(0, p_uni * st0, st0, device=xyz.device) % n_v).unsqueeze(0).expand(BT, -1)
        idx_list.extend([sal0, uni0])

        # View 1 (Left Wrist): 16 closest to left TCP + 16 stratified
        d1 = -(xyz[:, n_v:2 * n_v] - ltcp.unsqueeze(1)).norm(dim=-1)
        top1 = min(p_sal * 4, n_v)
        sal1 = d1.topk(top1, dim=1).indices[:, ::max(top1 // p_sal, 1)][:, :p_sal] + n_v
        uni1 = uni0 + n_v
        idx_list.extend([sal1, uni1])

        # View 2 (Right Wrist): 16 closest to right TCP + 16 stratified
        d2 = -(xyz[:, 2 * n_v:3 * n_v] - rtcp.unsqueeze(1)).norm(dim=-1)
        top2 = min(p_sal * 4, n_v)
        sal2 = d2.topk(top2, dim=1).indices[:, ::max(top2 // p_sal, 1)][:, :p_sal] + 2 * n_v
        uni2 = uni0 + 2 * n_v
        idx_list.extend([sal2, uni2])

        idx_c = torch.cat(idx_list, dim=1)  # (BT, 96)
        centers = torch.gather(xyz, 1, idx_c.unsqueeze(-1).expand(-1, -1, 3))
        c_rgb = torch.gather(rgb, 1, idx_c.unsqueeze(-1).expand(-1, -1, 3))
        # View ID one-hot for each patch center
        v_ids = torch.cat([
            torch.zeros(P, dtype=torch.long, device=xyz.device),
            torch.ones(P, dtype=torch.long, device=xyz.device),
            torch.full((P,), 2, dtype=torch.long, device=xyz.device),
        ], dim=0)
        c_voh = F.one_hot(v_ids, num_classes=3).float().unsqueeze(0).expand(BT, -1, -1)
        return centers, c_rgb, c_voh

    def _tokenize_frame(self, pc: torch.Tensor, raw_state: torch.Tensor, view_drop_mask: torch.Tensor = None):
        BT, N, C = pc.shape
        xyz = pc[..., :3]
        rgb = pc[..., 3:6]
        if C >= 7:
            vid = pc[..., 6].long().clamp(0, 2)
        else:
            n_v = N // 3
            vid = torch.cat([
                torch.zeros(n_v, dtype=torch.long, device=pc.device),
                torch.ones(n_v, dtype=torch.long, device=pc.device),
                torch.full((N - 2 * n_v,), 2, dtype=torch.long, device=pc.device),
            ]).unsqueeze(0).expand(BT, -1)
        v_oh = F.one_hot(vid, num_classes=3).float()  # (BT, N, 3)

        ltcp = raw_state[:, self.left_tcp_slice[0]:self.left_tcp_slice[1]]
        rtcp = raw_state[:, self.right_tcp_slice[0]:self.right_tcp_slice[1]]

        centers, c_rgb, c_voh = self._select_multiview_centers(xyz, rgb, ltcp, rtcp)
        dist = torch.cdist(centers, xyz)
        nn_idx = dist.topk(min(self.k_nn, N), dim=-1, largest=False).indices
        flat_idx = nn_idx.reshape(BT, -1)
        K_eff = nn_idx.shape[-1]

        grp_xyz = torch.gather(xyz, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).reshape(BT, self.num_patches, K_eff, 3)
        grp_rgb = torch.gather(rgb, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).reshape(BT, self.num_patches, K_eff, 3)
        grp_voh = torch.gather(v_oh, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).reshape(BT, self.num_patches, K_eff, 3)
        grp_sat = grp_rgb.max(dim=-1, keepdim=True).values - grp_rgb.min(dim=-1, keepdim=True).values

        rel_c = (grp_xyz - centers.unsqueeze(2)) * 16.0
        rgb_diff = grp_rgb - c_rgb.unsqueeze(2)
        d_l_vec = grp_xyz - ltcp[:, None, None, :]
        d_r_vec = grp_xyz - rtcp[:, None, None, :]
        prox_l = torch.exp(-(d_l_vec.pow(2).sum(dim=-1, keepdim=True)) / (0.05 ** 2))
        prox_r = torch.exp(-(d_r_vec.pow(2).sum(dim=-1, keepdim=True)) / (0.05 ** 2))

        pt_in = torch.cat([
            grp_xyz * 3.0, grp_rgb, grp_sat, rel_c, rgb_diff,
            d_l_vec * 6.0, d_r_vec * 6.0, prox_l, prox_r, grp_voh
        ], dim=-1)  # (BT, 96, 16, 24)
        pt_feat = self.pt_mlp(pt_in)
        p_max = pt_feat.max(dim=2).values
        p_mean = pt_feat.mean(dim=2)
        local_std = grp_xyz.std(dim=2, unbiased=False) * 16.0
        mean_rgb = grp_rgb.mean(dim=2)
        mean_prox = torch.cat([prox_l.mean(dim=2), prox_r.mean(dim=2)], dim=-1)
        c_geom = torch.cat([
            centers * 3.0,
            (centers - ltcp[:, None, :]) * 6.0,
            (centers - rtcp[:, None, :]) * 6.0,
        ], dim=-1)
        patch_tok = self.patch_proj(torch.cat([p_max, p_mean, c_geom, local_std, mean_rgb, mean_prox, c_voh], dim=-1))

        # Optional asymmetric wrist-view masking during JEPA Stage-1 occlusion-permanence pretraining!
        if view_drop_mask is not None:
            patch_tok = patch_tok * view_drop_mask  # (BT, 96, 1)

        cue_tok = self._extract_public_cues(xyz, rgb, ltcp, rtcp)
        return patch_tok, cue_tok

    def forward(self, pc: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor,
                drop_wrist_prob: float = 0.0) -> torch.Tensor:
        B, T, N, C = pc.shape
        view_mask = None
        if drop_wrist_prob > 0.0 and self.training:
            # Randomly drop left or right wrist patches for a subset of batch items (forces 3D permanence!)
            P = self.patches_per_view
            m = torch.ones((B, 1, self.num_patches, 1), device=pc.device)
            r = torch.rand(B, device=pc.device)
            drop_l = r < (drop_wrist_prob * 0.5)
            drop_r = (r >= (drop_wrist_prob * 0.5)) & (r < drop_wrist_prob)
            m[drop_l, :, P:2 * P, :] = 0.0
            m[drop_r, :, 2 * P:3 * P, :] = 0.0
            view_mask = m.expand(B, T, self.num_patches, 1).reshape(B * T, self.num_patches, 1)

        patches, cues = self._tokenize_frame(pc.reshape(B * T, N, C), state.reshape(B * T, -1), view_mask)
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


class ContactCFWorldModelV5(nn.Module):
    """3-Horizon Multi-View Contact-Aware Counterfactual World Model + 5-Head Dueling Critic."""

    def __init__(self, dim: int = 384, num_slots: int = 10, action_dim: int = 14,
                 horizon: int = 12, num_horizons: int = 3, fut_dim: int = 64,
                 phys_dim: int = 24, mode: str = 'jepa', ensemble_size: int = 5):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.horizon = horizon
        self.num_horizons = num_horizons
        self.fut_dim = fut_dim
        self.fut_scale = 0.5 * math.sqrt(fut_dim)
        self.phys_dim = phys_dim
        self.mode = mode
        self.ensemble_size = ensemble_size

        self.act_embed = nn.Sequential(nn.Linear(action_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.act_pos = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.fut_queries = nn.Parameter(torch.randn(1, num_horizons * num_slots, dim) * 0.02)
        self.act_summary = nn.Sequential(nn.Linear(horizon * action_dim, dim), nn.GELU(), nn.Linear(dim, dim))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 3, dropout=0.05,
            activation='gelu', batch_first=True, norm_first=True
        )
        self.predictor = nn.TransformerEncoder(enc_layer, num_layers=4)
        self.fut_norm = nn.LayerNorm(dim)
        self.jepa_head = nn.Linear(dim, fut_dim)
        self.phys_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, phys_dim))

        if mode != 'direct':
            self.slot_enc = nn.Sequential(
                nn.Linear(fut_dim * 2, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 128),
            )
            val_in = dim + num_horizons * 256
        else:
            val_in = dim + num_horizons * (phys_dim * 2)

        self.val_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(val_in, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.15),
                nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 5),
            )
            for _ in range(ensemble_size)
        ])

    def predict(self, z_t: torch.Tensor, act_chunk: torch.Tensor):
        B = z_t.shape[0]
        a_tok = self.act_embed(act_chunk) + self.act_pos[:, :act_chunk.shape[1]]
        a_sum = self.act_summary(act_chunk.reshape(B, -1)).unsqueeze(1)
        q_fut = self.fut_queries.expand(B, -1, -1) + a_sum
        seq = torch.cat([z_t, a_tok, q_fut], dim=1)
        out = self.predictor(seq)
        n_q = self.num_horizons * self.num_slots
        f_tok = self.fut_norm(out[:, -n_q:])
        f_jepa = F.normalize(self.jepa_head(f_tok), dim=-1) * self.fut_scale
        f_by_h = f_tok.reshape(B, self.num_horizons, self.num_slots, self.dim).mean(dim=2)
        f_phys = self.phys_head(f_by_h)
        return f_jepa, f_phys, f_tok

    def value(self, z_t: torch.Tensor, fut_repr: torch.Tensor, cur_repr: torch.Tensor):
        B = z_t.shape[0]
        z_m = z_t.mean(dim=1)
        if self.mode != 'direct':
            f_h = fut_repr.reshape(B, self.num_horizons, self.num_slots, self.fut_dim)
            cur_e = cur_repr.unsqueeze(1).expand(-1, self.num_horizons, -1, -1)
            df = f_h - cur_e
            s_feat = self.slot_enc(torch.cat([f_h, df], dim=-1))
            pooled = torch.cat([s_feat.mean(dim=2), s_feat.max(dim=2).values], dim=-1).reshape(B, -1)
            feat = torch.cat([z_m, pooled], dim=-1)
        else:
            df = fut_repr - cur_repr
            feat = torch.cat([z_m, fut_repr.reshape(B, -1), df.reshape(B, -1)], dim=-1)
        preds = torch.stack([h(feat) for h in self.val_heads], dim=1)  # (B, E, 5)
        return preds, preds.mean(dim=1)

    @staticmethod
    def score_from_preds(preds: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
        p_succ = torch.sigmoid(preds[..., 0])
        p_c1 = torch.sigmoid(preds[..., 1])
        p_c2 = torch.sigmoid(preds[..., 2])
        prog = 0.35 * torch.tanh(preds[..., 3]) + 0.65 * torch.tanh(preds[..., 4])
        sc = 2.5 * p_succ + 0.40 * (p_c1 + p_c2) + 0.85 * prog
        return sc.mean(dim=1) - beta * sc.std(dim=1, unbiased=False)


class BidirectionalJAFDiTBlockV5(nn.Module):
    """Dual-Stream Block with Separate Active-Init Gates for Imagined Future & WM Physical Feedback."""

    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 3.0, dropout: float = 0.05,
                 has_future_stream: bool = True, init_gate: float = 0.08):
        super().__init__()
        self.has_future_stream = has_future_stream

        # Clean Action Stream (100% identical capacity to Action-only DiT)
        self.a_norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.a_self = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.a_norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.z_norm = nn.LayerNorm(dim)
        self.a_cross_z = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.a_norm3 = nn.LayerNorm(dim, elementwise_affine=False)
        self.a_mlp = SwiGLU(dim, int(dim * mlp_ratio), dropout=dropout)
        self.a_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.a_ada[-1].weight)
        nn.init.zeros_(self.a_ada[-1].bias)

        if has_future_stream:
            self.f_norm1 = nn.LayerNorm(dim, elementwise_affine=False)
            self.f_self = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            self.f_norm2 = nn.LayerNorm(dim, elementwise_affine=False)
            self.f_cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            self.f_norm3 = nn.LayerNorm(dim, elementwise_affine=False)
            self.f_mlp = SwiGLU(dim, int(dim * mlp_ratio), dropout=dropout)
            self.f_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
            nn.init.zeros_(self.f_ada[-1].weight)
            nn.init.zeros_(self.f_ada[-1].bias)

            # Separate calibrated cross-modal gates: imagined future + WM discrepancy feedback!
            self.a_norm_fut = nn.LayerNorm(dim)
            self.fut_kv_norm = nn.LayerNorm(dim)
            self.a_cross_fut = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            self.gate_fut = nn.Parameter(torch.full((1, 1, dim), init_gate))

            self.a_norm_wm = nn.LayerNorm(dim)
            self.wm_kv_norm = nn.LayerNorm(dim)
            self.a_cross_wm = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
            self.gate_wm = nn.Parameter(torch.full((1, 1, dim), init_gate))

    def forward(self, a: torch.Tensor, f: torch.Tensor, z_t: torch.Tensor, cond: torch.Tensor,
                wm_fb_tok: torch.Tensor = None, mask_jepa: bool = False):
        zn = self.z_norm(z_t)

        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.a_ada(cond).chunk(9, dim=-1)
        h = self.a_norm1(a) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        a = a + g1.unsqueeze(1) * self.a_self(h, h, h, need_weights=False)[0]
        h = self.a_norm2(a) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        a = a + g2.unsqueeze(1) * self.a_cross_z(h, zn, zn, need_weights=False)[0]

        if self.has_future_stream and f is not None and (not mask_jepa):
            fs1, fsc1, fg1, fs2, fsc2, fg2, fs3, fsc3, fg3 = self.f_ada(cond).chunk(9, dim=-1)
            fh = self.f_norm1(f) * (1.0 + fsc1.unsqueeze(1)) + fs1.unsqueeze(1)
            f = f + fg1.unsqueeze(1) * self.f_self(fh, fh, fh, need_weights=False)[0]
            f_ctx = torch.cat([zn, self.a_norm_fut(a)], dim=1)
            fh = self.f_norm2(f) * (1.0 + fsc2.unsqueeze(1)) + fs2.unsqueeze(1)
            f = f + fg2.unsqueeze(1) * self.f_cross(fh, f_ctx, f_ctx, need_weights=False)[0]
            fh = self.f_norm3(f) * (1.0 + fsc3.unsqueeze(1)) + fs3.unsqueeze(1)
            f = f + fg3.unsqueeze(1) * self.f_mlp(fh)

            f_kv = self.fut_kv_norm(f)
            delta_f = self.a_cross_fut(self.a_norm_fut(a), f_kv, f_kv, need_weights=False)[0]
            a = a + torch.tanh(self.gate_fut) * delta_f

            if wm_fb_tok is not None:
                w_kv = self.wm_kv_norm(wm_fb_tok)
                delta_w = self.a_cross_wm(self.a_norm_wm(a), w_kv, w_kv, need_weights=False)[0]
                a = a + torch.tanh(self.gate_wm) * delta_w

        h = self.a_norm3(a) * (1.0 + sc3.unsqueeze(1)) + s3.unsqueeze(1)
        a = a + g3.unsqueeze(1) * self.a_mlp(h)
        return a, f


class BidirectionalJAFDiTV5(nn.Module):
    def __init__(self, dim: int = 384, num_slots: int = 10, action_dim: int = 14,
                 horizon: int = 12, num_horizons: int = 3, fut_dim: int = 64,
                 phys_dim: int = 24, mode: str = 'jepa', depth: int = 6, heads: int = 8):
        super().__init__()
        self.dim = dim
        self.horizon = horizon
        self.num_horizons = num_horizons
        self.action_dim = action_dim
        self.mode = mode
        self.has_joint_future = mode in ('jepa', 'direct')
        self.num_fut_tokens = (num_horizons * num_slots) if mode == 'jepa' else (num_horizons if mode == 'direct' else 0)
        fut_in_dim = fut_dim if mode == 'jepa' else phys_dim

        self.act_in = nn.Linear(action_dim, dim)
        self.act_pos = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.act_vel_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, action_dim))
        self.outcome_emb = nn.Embedding(3, dim)
        nn.init.zeros_(self.outcome_emb.weight)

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
        self.blocks = nn.ModuleList([
            BidirectionalJAFDiTBlockV5(dim, heads=heads, has_future_stream=self.has_joint_future)
            for _ in range(depth)
        ])

    def forward(self, x_act: torch.Tensor, x_fut: torch.Tensor, tau: torch.Tensor,
                z_t: torch.Tensor, outcome_id: torch.Tensor = None,
                wm_fb: torch.Tensor = None, mask_jepa: bool = False):
        cond = self.tau_mlp(sinusoidal_embedding(tau * 100.0, self.dim)) + self.z_cond(z_t.mean(dim=1))
        if outcome_id is not None:
            cond = cond + self.outcome_emb(outcome_id)
        a = self.act_in(x_act) + self.act_pos[:, :x_act.shape[1]]
        f = (self.fut_in(x_fut) + self.fut_pos) if (self.has_joint_future and x_fut is not None and not mask_jepa) else None
        fb_tok = (self.fb_proj(wm_fb) + self.fb_pos) if (self.has_joint_future and wm_fb is not None and not mask_jepa) else None
        for blk in self.blocks:
            a, f = blk(a, f, z_t, cond, wm_fb_tok=fb_tok, mask_jepa=mask_jepa)
        v_act = self.act_vel_out(a)
        v_fut = self.fut_vel_out(f) if (f is not None) else None
        return v_act, v_fut


class OCCJADv5Policy(nn.Module):
    """Unified Multi-View Contact-Aware OC-CJAD v5 Policy."""

    def __init__(self, mode: str = 'jepa', state_dim: int = 46, action_dim: int = 14,
                 dim: int = 384, num_slots: int = 10, patches_per_view: int = 32,
                 horizon: int = 12, num_horizons: int = 3, fut_dim: int = 64,
                 phys_dim: int = 24, hist_len: int = 4, depth: int = 6,
                 left_tcp_slice=(28, 31), right_tcp_slice=(35, 38), num_tasks: int = 8):
        super().__init__()
        assert mode in ('action', 'aux', 'direct', 'jepa')
        self.mode = mode
        self.dim = dim
        self.num_slots = num_slots
        self.patches_per_view = patches_per_view
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_horizons = num_horizons
        self.fut_dim = fut_dim
        self.fut_scale = 0.5 * math.sqrt(fut_dim)
        self.phys_dim = phys_dim
        self.hist_len = hist_len

        self.register_buffer('phys_mean', torch.zeros(phys_dim))
        self.register_buffer('phys_std', torch.ones(phys_dim))

        self.encoder = MultiViewContactSlotEncoderV5(
            state_dim=state_dim, dim=dim, num_slots=num_slots, patches_per_view=patches_per_view,
            hist_len=hist_len, left_tcp_slice=left_tcp_slice, right_tcp_slice=right_tcp_slice, num_tasks=num_tasks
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
            self.world = ContactCFWorldModelV5(
                dim=dim, num_slots=num_slots, action_dim=action_dim,
                horizon=horizon, num_horizons=num_horizons, fut_dim=fut_dim,
                phys_dim=phys_dim, mode=mode
            )
            self.wm_encoder = copy.deepcopy(self.encoder)
            for p in self.wm_encoder.parameters():
                p.requires_grad_(False)
            self.wm_frozen = False
        else:
            self.world = None
            self.wm_encoder = None
            self.wm_frozen = False

        self.dit = BidirectionalJAFDiTV5(
            dim=dim, num_slots=num_slots, action_dim=action_dim,
            horizon=horizon, num_horizons=num_horizons, fut_dim=fut_dim,
            phys_dim=phys_dim, mode=mode, depth=depth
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
    def update_ema(self, decay: float = 0.994):
        if self.target_encoder is None:
            return
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)
        for p_o, p_t in zip(self.slot_to_fut.parameters(), self.target_proj.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)

    @torch.no_grad()
    def freeze_world_snapshot(self):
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
    def encode_target_horizons(self, pc_list, state_list, task_id):
        feats = []
        for pc_h, st_h in zip(pc_list, state_list):
            zh = self.target_encoder(pc_h, st_h, task_id, drop_wrist_prob=0.0)
            fh = F.normalize(self.target_proj(zh), dim=-1) * self.fut_scale
            feats.append(fh)
        return torch.cat(feats, dim=1)

    def build_wm_feedback(self, z_wm: torch.Tensor, act_est: torch.Tensor, fut_est: torch.Tensor):
        f_jepa, f_phys, _ = self.world.predict(z_wm, act_est)
        realized = f_jepa if self.mode == 'jepa' else f_phys
        cur_r = self.current_fut_repr(z_wm)
        v_preds, _ = self.world.value(z_wm, realized, cur_r)
        v_mean = v_preds.mean(dim=1)
        diff = realized - fut_est
        v_exp = v_mean.unsqueeze(1).expand(-1, realized.shape[1], -1)
        return torch.cat([realized, diff, v_exp], dim=-1), realized, v_preds

    def _consistency_error(self, realized: torch.Tensor, imagined: torch.Tensor) -> torch.Tensor:
        if self.mode == 'jepa':
            return (1.0 - F.cosine_similarity(realized, imagined, dim=-1)).mean(dim=1)
        return (realized - imagined).pow(2).mean(dim=(1, 2))

    @torch.no_grad()
    def sample_actions(self, pc: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor,
                       *, steps: int = 12, num_particles: int = 1, mask_jepa: bool = False,
                       cfg_mode: str = 'adacf', cf_cfg: float = 0.35, lcb_beta: float = 0.40,
                       cons_weight: float = 0.35, two_stage_fk: bool = False,
                       masked_select: str = 'first', generator: torch.Generator = None):
        B = pc.shape[0]
        device = pc.device
        z_pol = self.encoder(pc, state, task_id, drop_wrist_prob=0.0)
        use_joint = self.dit.has_joint_future
        use_wm = use_joint and (not mask_jepa) and (self.world is not None)

        z_wm = self.wm_encoder(pc, state, task_id, drop_wrist_prob=0.0) if use_wm else None
        cur_r = self.current_fut_repr(z_wm) if use_wm else None

        M = num_particles
        z_pol_e = z_pol.repeat_interleave(M, dim=0)
        z_wm_e = z_wm.repeat_interleave(M, dim=0) if use_wm else None
        cur_e = cur_r.repeat_interleave(M, dim=0) if use_wm else None
        BM = B * M

        x_act = torch.randn((BM, self.horizon, self.action_dim), device=device, generator=generator)
        if use_joint and (not mask_jepa):
            f_shape = (BM, self.dit.num_fut_tokens, self.fut_dim if self.mode == 'jepa' else self.phys_dim)
            x_fut = torch.randn(f_shape, device=device, generator=generator)
        else:
            x_fut = None

        y_win = torch.ones(BM, dtype=torch.long, device=device)
        y_fail = torch.zeros(BM, dtype=torch.long, device=device)
        taus = torch.linspace(1.0, 0.0, steps + 1, device=device)
        dt = 1.0 / steps
        wm_fb = None
        fk_step1 = steps // 2
        fk_step2 = (3 * steps) // 4
        risk_scale = torch.ones((BM, 1, 1), device=device)

        for i in range(steps):
            tau_c = taus[i]
            tau_f = float(tau_c)
            tau_vec = tau_c.expand(BM)
            v_act, v_fut = self.dit(x_act, x_fut, tau_vec, z_pol_e, outcome_id=y_win,
                                    wm_fb=wm_fb, mask_jepa=mask_jepa)

            w_eff = None
            if use_wm and cf_cfg > 0.0:
                if cfg_mode == 'const' and 0.12 <= tau_f <= 0.88:
                    w_eff = cf_cfg
                elif cfg_mode == 'adacf':
                    if M == 1:
                        if 0.08 <= tau_f <= 0.85:
                            w_eff = cf_cfg * risk_scale * math.sin(math.pi * (tau_f - 0.08) / 0.77)
                    else:
                        if i > fk_step1 and tau_f >= 0.06:
                            phase = (tau_f - 0.06) / max(0.50 - 0.06, 1e-3)
                            w_eff = cf_cfg * risk_scale * math.sin(math.pi * min(max(phase, 0.0), 1.0))

            if w_eff is not None:
                v_fail, _ = self.dit(x_act, None, tau_vec, z_pol_e, outcome_id=y_fail,
                                     wm_fb=None, mask_jepa=True)
                v_act = v_act + w_eff * (v_act - v_fail)

            a0_est = (x_act + tau_c * v_act).clamp(-1.0, 1.0)
            f0_est = (x_fut + tau_c * v_fut) if (x_fut is not None) else None
            if f0_est is not None and self.mode == 'jepa':
                f0_est = F.normalize(f0_est, dim=-1) * self.fut_scale

            x_act = x_act + dt * v_act
            if x_fut is not None:
                x_fut = x_fut + dt * v_fut

            if use_wm and float(taus[i + 1]) <= 0.70 and i < steps - 1:
                wm_fb, realized, v_preds = self.build_wm_feedback(z_wm_e, a0_est, f0_est)
                p_succ = torch.sigmoid(v_preds[..., 0].mean(dim=1))
                risk_scale = (0.5 + 1.0 * (1.0 - p_succ).clamp(0.0, 1.0))[:, None, None]

                do_fk = (M > 1) and ((i == fk_step1) or (two_stage_fk and M >= 16 and i == fk_step2))
                if do_fk:
                    lcb = self.world.score_from_preds(v_preds, beta=lcb_beta)
                    cons_err = self._consistency_error(realized, f0_est)
                    pot = (lcb - cons_weight * cons_err).reshape(B, M)
                    top_k = max(M // 2, 1) if i == fk_step1 else max(M // 4, 2)
                    elite = pot.topk(top_k, dim=1).indices
                    gather_idx = elite.repeat(1, (M + top_k - 1) // top_k)[:, :M]
                    flat_g = (torch.arange(B, device=device)[:, None] * M + gather_idx).reshape(-1)
                    x_act = x_act[flat_g]
                    x_fut = x_fut[flat_g]
                    wm_fb = wm_fb[flat_g]
                    risk_scale = risk_scale[flat_g]
                    rejuv = (0.05 if i == fk_step1 else 0.025) * float(taus[i + 1])
                    x_act = x_act + rejuv * torch.randn(x_act.shape, device=device, generator=generator)
                    x_fut = x_fut + rejuv * torch.randn(x_fut.shape, device=device, generator=generator)
            else:
                wm_fb = None

        final_act = x_act.clamp(-1.0, 1.0)
        info = {}
        if M == 1:
            return final_act, info

        acts_3d = final_act.reshape(B, M, self.horizon, self.action_dim)
        if use_wm:
            f_jepa, f_phys, _ = self.world.predict(z_wm_e, final_act)
            realized = f_jepa if self.mode == 'jepa' else f_phys
            f_final = F.normalize(x_fut, dim=-1) * self.fut_scale if self.mode == 'jepa' else x_fut
            v_preds, _ = self.world.value(z_wm_e, realized, cur_e)
            lcb = self.world.score_from_preds(v_preds, beta=lcb_beta)
            cons_err = self._consistency_error(realized, f_final)
            energy = lcb - cons_weight * cons_err
            best_idx = energy.reshape(B, M).argmax(dim=1)
            return acts_3d[torch.arange(B, device=device), best_idx], info

        if masked_select == 'medoid':
            flat = acts_3d.reshape(B, M, -1)
            best_idx = torch.cdist(flat, flat, p=2).mean(dim=-1).argmin(dim=1)
            return acts_3d[torch.arange(B, device=device), best_idx], info
        return acts_3d[:, 0], info


# ==============================================================================
# Competitive Published SOTA Baseline: DP3-MultiView (Ze et al., RSS 2024)
# PointNet-LN Multi-View 3D Encoder + 1D FiLM Conditional Residual U-Net
# Trained on the EXACT SAME 3-view 1,536-pt RGB-D + 46-d proprioception dataset!
# ==============================================================================
class CondResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=kernel_size // 2)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, out_ch * 2))
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.mish(self.gn1(self.conv1(x)))
        scale, bias = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)
        h = F.mish(self.gn2(self.conv2(h)))
        return h + self.skip(x)


class DP3MultiViewPolicy(nn.Module):
    """Published 3D Diffusion Policy (DP3, Ze et al., RSS 2024) upgraded to 3-View RGB-D + 46-d State."""

    def __init__(self, state_dim: int = 46, action_dim: int = 14, horizon: int = 12,
                 hist_len: int = 4, num_tasks: int = 8):
        super().__init__()
        self.mode = 'dp3_mv'
        self.horizon = horizon
        self.action_dim = action_dim
        self.hist_len = hist_len
        self.world = None

        self.register_buffer('state_mean', torch.zeros(state_dim))
        self.register_buffer('state_std', torch.ones(state_dim))

        # Per-view DP3 PointNet-LayerNorm encoders (head, left_wrist, right_wrist -> 3 * 128 = 384)
        def make_pn():
            return nn.Sequential(
                nn.Linear(12, 128), nn.LayerNorm(128), nn.ReLU(),
                nn.Linear(128, 256), nn.LayerNorm(256), nn.ReLU(),
                nn.Linear(256, 512), nn.LayerNorm(512), nn.ReLU(),
                nn.Linear(512, 128), nn.LayerNorm(128),
            )
        self.pn_head = make_pn()
        self.pn_left = make_pn()
        self.pn_right = make_pn()
        self.state_mlp = nn.Sequential(nn.Linear(state_dim, 128), nn.LayerNorm(128), nn.Mish(), nn.Linear(128, 128))
        self.task_emb = nn.Embedding(num_tasks, 128)

        obs_dim = hist_len * (384 + 128) + 128  # 2176
        self.obs_proj = nn.Sequential(nn.Linear(obs_dim, 512), nn.LayerNorm(512), nn.Mish(), nn.Linear(512, 512))
        self.tau_mlp = nn.Sequential(nn.Linear(256, 512), nn.Mish(), nn.Linear(512, 512))

        cond_dim = 512
        # 1D Conditional U-Net (down: 256 -> 512 -> 1024, mid: 1024, up: 512 -> 256)
        self.in_conv = nn.Conv1d(action_dim, 256, 3, padding=1)
        self.d1 = CondResBlock1D(256, 256, cond_dim)
        self.down1 = nn.Conv1d(256, 512, 3, stride=2, padding=1)  # 12 -> 6
        self.d2 = CondResBlock1D(512, 512, cond_dim)
        self.down2 = nn.Conv1d(512, 1024, 3, stride=2, padding=1)  # 6 -> 3
        self.mid1 = CondResBlock1D(1024, 1024, cond_dim)
        self.mid2 = CondResBlock1D(1024, 1024, cond_dim)
        self.up2 = nn.ConvTranspose1d(1024, 512, 4, stride=2, padding=1)  # 3 -> 6
        self.u2 = CondResBlock1D(1024, 512, cond_dim)
        self.up1 = nn.ConvTranspose1d(512, 256, 4, stride=2, padding=1)  # 6 -> 12
        self.u1 = CondResBlock1D(512, 256, cond_dim)
        self.out_conv = nn.Sequential(nn.GroupNorm(8, 256), nn.Mish(), nn.Conv1d(256, action_dim, 3, padding=1))

    def set_norm_stats(self, state_mean, state_std, phys_mean=None, phys_std=None):
        self.state_mean.copy_(torch.as_tensor(state_mean, dtype=torch.float32))
        self.state_std.copy_(torch.as_tensor(state_std, dtype=torch.float32).clamp(min=1e-2))

    def encode_obs(self, pc: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        B, T, N, _ = pc.shape
        n_v = N // 3
        ltcp = state[..., 28:31].unsqueeze(2)  # (B, T, 1, 3)
        rtcp = state[..., 35:38].unsqueeze(2)
        xyz, rgb = pc[..., :3], pc[..., 3:6]
        feat = torch.cat([xyz * 3.0, rgb, (xyz - ltcp) * 6.0, (xyz - rtcp) * 6.0], dim=-1)  # (B, T, N, 12)
        f_h = self.pn_head(feat[:, :, :n_v]).max(dim=2).values
        f_l = self.pn_left(feat[:, :, n_v:2 * n_v]).max(dim=2).values
        f_r = self.pn_right(feat[:, :, 2 * n_v:3 * n_v]).max(dim=2).values
        norm_st = (state - self.state_mean) / self.state_std.clamp(min=1e-3)
        f_s = self.state_mlp(norm_st)
        per_t = torch.cat([f_h, f_l, f_r, f_s], dim=-1).reshape(B, -1)
        return self.obs_proj(torch.cat([per_t, self.task_emb(task_id)], dim=-1))

    def forward_vel(self, x_act: torch.Tensor, tau: torch.Tensor, obs_cond: torch.Tensor) -> torch.Tensor:
        cond = obs_cond + self.tau_mlp(sinusoidal_embedding(tau * 100.0, 256))
        h = self.in_conv(x_act.transpose(1, 2))  # (B, 256, 12)
        h1 = self.d1(h, cond)
        h2 = self.d2(self.down1(h1), cond)
        hm = self.mid2(self.mid1(self.down2(h2), cond), cond)
        u2 = self.u2(torch.cat([self.up2(hm), h2], dim=1), cond)
        u1 = self.u1(torch.cat([self.up1(u2), h1], dim=1), cond)
        return self.out_conv(u1).transpose(1, 2)

    @torch.no_grad()
    def sample_actions(self, pc: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor,
                       *, steps: int = 12, num_particles: int = 1, generator: torch.Generator = None, **kwargs):
        B = pc.shape[0]
        obs_c = self.encode_obs(pc, state, task_id)
        x = torch.randn((B, self.horizon, self.action_dim), device=pc.device, generator=generator)
        taus = torch.linspace(1.0, 0.0, steps + 1, device=pc.device)
        dt = 1.0 / steps
        for i in range(steps):
            v = self.forward_vel(x, taus[i].expand(B), obs_c)
            x = x + dt * v
        return x.clamp(-1.0, 1.0), {}
