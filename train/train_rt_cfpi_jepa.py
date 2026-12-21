"""Unified 4-Task RoboTwin 2.0 Trainer for `CFPI-JEPA`, `CFPI-Distill`, and Matched-Resource Strong Baselines
(`Aux-SameRes` & `AAWR-Flow`).

Trains on the exact same `fit`-split dataset (`data_rt_v52_dino` + `data_rt_cdjepa` + `data_rt_v54_aug` +
`data_rt_cfpi` on-policy failure/recovery pairs & 6-branch regret dataset) across three fair modes:
  - `--mode cfpi`        : Full `CFPI-JEPA` (Stage-1 Regret-VoI Dual-Subspace JEPA + Head Calibration ->
                           Stage-2 JEPA Quotient-Advantage Flow + On-Policy Counterfactual Bridge +
                           Differentiable In-Training JEPA Rollout Policy Gradient -> Stage-3 `CFPI-Distill`).
  - `--mode aawr`        : Matched-Resource `AAWR-Flow` (2025/2026 Asymmetric Privileged-Critic Advantage-Weighted
                           Residual Flow RL on the exact same `CFPIResidualFlowDiT` capacity & data, without JEPA).
  - `--mode aux_sameres` : Matched-Resource `Future-Aux` retrained on the exact same expanded `fit` dataset.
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

from cfpi_jepa import CFPIJEPARoboTwinPolicy, orth_covariance_loss
from dataset_rt import GRIP_IDXS
from dataset_rt_v52 import apply_mat_safe_3d_dr_
from oc_cjad_v5 import vicreg_loss
from rt_v52_common import HORIZON_V52, PHYS_DIM_V52, STATE_DIM_V52
from train_rt_cd_jepa import (
    POLICY_TASKS_4,
    SABOTAGED_CF,
    SLOW_BRANCHES,
    RoboTwinCDDataset,
    _load_h5_cd,
    _make_warmup_cosine,
    _weighted_action_loss,
    update_ema_weights,
)


class PrivilegedAdvantageCriticRT(nn.Module):
    """Training-Only Asymmetric Privileged Critic `V_priv(z_pol, phys_24d, phys_params)` for `AAWR-Flow`."""

    def __init__(self, dim: int = 384, phys_dim: int = 24, action_dim: int = 14, horizon: int = 16):
        super().__init__()
        self.v_net = nn.Sequential(
            nn.Linear(dim + phys_dim + 2, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1),
        )
        self.q_net = nn.Sequential(
            nn.Linear(dim + phys_dim + 2 + horizon * action_dim, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1),
        )

    def forward_v(self, z_pol: torch.Tensor, phys_n: torch.Tensor, phys_params: torch.Tensor) -> torch.Tensor:
        p_in = torch.stack([torch.log(phys_params[:, 0].clamp(min=0.2)), phys_params[:, 1] - 0.70], dim=-1)
        return self.v_net(torch.cat([z_pol.mean(1).detach(), phys_n, p_in], dim=-1)).squeeze(-1)

    def forward_q(self, z_pol: torch.Tensor, phys_n: torch.Tensor, phys_params: torch.Tensor,
                  act: torch.Tensor) -> torch.Tensor:
        B = act.shape[0]
        p_in = torch.stack([torch.log(phys_params[:, 0].clamp(min=0.2)), phys_params[:, 1] - 0.70], dim=-1)
        return self.q_net(torch.cat([z_pol.mean(1).detach(), phys_n, p_in, act.reshape(B, -1)], dim=-1)).squeeze(-1)


def _apply_fingertip_and_target_safe_dino_aug_(b: dict, tip_offset: float = 0.155):
    """Fingertip- & Target-Pad-Safe Background Clutter Augmentation.

    Fixes the `+0.155 m` wrist-flange offset bug in `_apply_clutter_dino_aug_` that previously masked out
    true fingertip contact patches AND the 0.5 mm colored visual pad in `stamp_seal`!
    """
    dg = b['dg0']     # (B, L, 240, 68)
    dc = b['dc0']     # (B, L, 3, 384)
    st = b['st0'].float()
    dev = dg.device
    B = dg.shape[0]
    if torch.rand(1, device=dev).item() < 0.60:
        xyz = dg[..., :3].float()
        # Compute TRUE world-frame fingertips (`+0.155 m` along local +X of `wxyz` quaternion)
        tips = []
        for (s0, s1), (q0, q1) in (((28, 31), (31, 35)), ((35, 38), (38, 42))):
            pos = st[..., s0:s1]
            quat = F.normalize(st[..., q0:q1], dim=-1, eps=1e-6)
            w, x, y, z = quat.unbind(dim=-1)
            ex = torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)], dim=-1)
            tips.append((pos + tip_offset * ex).unsqueeze(2))
            tips.append(pos.unsqueeze(2))

        far_tips = torch.ones_like(xyz[..., :1], dtype=torch.bool)
        for tp in tips:
            far_tips = far_tips & ((xyz - tp).pow(2).sum(-1, keepdim=True) > (0.15 ** 2))
        # Protect central tabletop target zone (`stamp_seal` colored pad, `place_shoe` mat, `target_box`) from zero-masking!
        in_target_zone = (
            (xyz[..., 0:1].abs() < 0.28)
            & (xyz[..., 1:2] > -0.24) & (xyz[..., 1:2] < 0.22)
            & (xyz[..., 2:3] > 0.72) & (xyz[..., 2:3] < 0.86)
        )
        outer_bg = (far_tips & (~in_target_zone)).to(dg.dtype)
        inner_bg = (far_tips & in_target_zone).to(dg.dtype)
        drop_bg = (torch.rand((B, 1, dg.shape[2], 1), device=dev) < 0.22).to(dg.dtype) * outer_bg
        noise = torch.randn_like(dg[..., 4:])
        dg[..., 4:] = dg[..., 4:] * (1.0 - drop_bg) + outer_bg * noise * 0.30 + inner_bg * noise * 0.08
        dc.add_(torch.randn_like(dc) * 0.14)


def load_rt_cfpi_split(base_dino_dir: Path, cd_dir: Path, v54_dir: Path, cfpi_dir: Path,
                       split: str, phase4_root: Path = None):
    """Load complete `fit` (or `development`) RoboTwin dataset with strict split isolation."""
    trajs, id_to_idx, by_source = [], {}, {}
    for fp in sorted(base_dino_dir.glob(f'{split}_*.h5')):
        _load_h5_cd(fp, trajs, id_to_idx, by_source)
    if cd_dir is not None and cd_dir.exists():
        _load_h5_cd(cd_dir / f'{split}_stamp_seal.h5', trajs, id_to_idx, by_source)
        if split == 'fit':
            for fp in sorted(cd_dir.glob('fit_cd_triplets_*.h5')):
                _load_h5_cd(fp, trajs, id_to_idx, by_source)
    if split == 'fit' and v54_dir is not None and v54_dir.exists():
        for fp in sorted(v54_dir.glob('fit_v54_*.h5')):
            _load_h5_cd(fp, trajs, id_to_idx, by_source)
    if split == 'fit' and cfpi_dir is not None and cfpi_dir.exists():
        for fp in sorted(cfpi_dir.glob('fit_cfpi_onpolicy_*.h5')):
            _load_h5_cd(fp, trajs, id_to_idx, by_source)

    # Normalize `source_key` for `priv_phys_rec` / `cf_onpol_fail` pairs (`.../priv_phys_rec` already shares `source_key`)
    for idx, tr in enumerate(trajs):
        if tr.branch == 'priv_phys_rec':
            tr.is_fast_win = (tr.end_success > 0.5)

    cf_equiv, cf_bifurc = [], []
    if phase4_root is not None:
        cf_path = phase4_root / 'robot_phase4' / 'counterfactual_pairs.jsonl'
        if cf_path.exists():
            with cf_path.open(encoding='utf-8') as f:
                for line in f:
                    p = json.loads(line)
                    if p.get('platform') != 'RoboTwin' or p.get('split') != split or not p.get('usable'):
                        continue
                    ia, ib = id_to_idx.get(p['reference_id']), id_to_idx.get(p['alternative_id'])
                    if ia is None or ib is None:
                        continue
                    ta, tb = trajs[ia], trajs[ib]
                    if ta.is_corrupt_rand or tb.is_corrupt_rand:
                        continue
                    ct = int(p.get('camera_tick', p.get('decision_tick', 0)))
                    fa = int(np.clip(np.searchsorted(ta.ticks, ct), 0, ta.F - 2))
                    fb = int(np.clip(np.searchsorted(tb.ticks, ct), 0, tb.F - 2))
                    if ta.end_success > 0.5 and tb.end_success > 0.5:
                        cf_equiv.append((ia, fa, ib, fb))
                    elif ta.end_success != tb.end_success:
                        cf_bifurc.append((ia, fa, ib, fb) if ta.end_success > tb.end_success else (ib, fb, ia, fa))

    for _, idxs in by_source.items():
        if len(idxs) < 2:
            continue
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                ia, ib = idxs[i], idxs[j]
                ta, tb = trajs[ia], trajs[ib]
                if ta.cond != tb.cond or ta.is_corrupt_rand or tb.is_corrupt_rand:
                    continue
                ct = max(ta.rec_start_tick, tb.rec_start_tick)
                if ct <= 0:
                    ct = int(min(ta.ticks[-1], tb.ticks[-1]) * 0.55)
                fa = int(np.clip(np.searchsorted(ta.ticks, ct), 0, ta.F - 2))
                fb = int(np.clip(np.searchsorted(tb.ticks, ct), 0, tb.F - 2))
                if float(np.max(np.abs(ta.chunks[fa, :4] - tb.chunks[fb, :4]))) < 1.2e-2:
                    continue
                if ta.end_success > 0.5 and tb.end_success > 0.5:
                    cf_equiv.append((ia, fa, ib, fb))
                elif ta.end_success != tb.end_success:
                    w_pair = (ia, fa, ib, fb) if ta.end_success > tb.end_success else (ib, fb, ia, fa)
                    cf_bifurc.append(w_pair)
                    if trajs[w_pair[2]].branch == 'cf_onpol_fail' or trajs[w_pair[2]].branch in SABOTAGED_CF:
                        cf_bifurc.append(w_pair)
                        cf_bifurc.append(w_pair)  # Emphasize true on-policy failure vs recovery bifurcations!

    return trajs, cf_equiv, cf_bifurc, by_source


class RoboTwinCFPIDataset(RoboTwinCDDataset):
    """Extends `RoboTwinCDDataset` with dedicated on-policy failure-to-recovery pair pool & safe DINO aug."""

    def __init__(self, trajs, cf_equiv, cf_bifurc, by_source, policy_tasks=POLICY_TASKS_4):
        super().__init__(trajs, cf_equiv, cf_bifurc, by_source, policy_tasks=policy_tasks)
        # Dedicated pools:
        #   1. `drop_onpol_pairs`: exact `off==0` paired `(priv_phys_rec, cf_onpol_fail)` for `cf_regime_head` & `q_heads`
        #   2. `onpol_pairs`: strictly IN-MANIFOLD same-state counterfactual bifurcations (`cf_bifurc` excluding
        #      out-of-manifold open-gripper free-fall waits) for Stage-2A `L_CF_Bridge` & `L_Riem`!
        self.drop_onpol_pairs = []
        self.onpol_pairs = [
            (int(ia), int(fa), int(ib), int(fb))
            for (ia, fa, ib, fb) in cf_bifurc
            if trajs[int(ia)].branch != 'priv_phys_rec'
        ]
        self.rec_by_task = {t: [] for t in policy_tasks}
        for sk, idxs in by_source.items():
            wins = [i for i in idxs if trajs[i].branch == 'priv_phys_rec' and trajs[i].end_success > 0.5]
            fails = [i for i in idxs if trajs[i].branch == 'cf_onpol_fail' and trajs[i].end_success < 0.5]
            for iw in wins:
                tw = trajs[iw]
                for fi in range(tw.F - 1):
                    if tw.ticks[fi] >= tw.rec_start_tick - 12:
                        if tw.task in self.rec_by_task:
                            self.rec_by_task[tw.task].append([iw, fi])
                f0 = int(np.clip(np.searchsorted(tw.ticks, tw.rec_start_tick), 0, tw.F - 2))
                arm_v = float(np.linalg.norm(tw.chunks[f0, :4, :6]) + np.linalg.norm(tw.chunks[f0, :4, 7:13]))
                in_hand_f0 = (float(np.min(tw.state[f0, 42:44])) < 0.55) and (arm_v > 0.08)
                for il in fails:
                    tl = trajs[il]
                    fl0 = int(np.clip(np.searchsorted(tl.ticks, tw.ticks[f0]), 0, tl.F - 1))
                    if abs(int(tw.ticks[f0]) - int(tl.ticks[fl0])) <= 18:
                        if float(np.max(np.abs(tw.chunks[f0, :4] - tl.chunks[fl0, :4]))) > 0.020:
                            self.drop_onpol_pairs.append((iw, f0, il, fl0))
                            if in_hand_f0:
                                self.onpol_pairs.append((iw, f0, il, fl0))
                                self.onpol_pairs.append((iw, f0, il, fl0))
        # Remove `priv_phys_rec` from `policy_by_task` so in-manifold base/CFPI flow is never bimodally diluted;
        # `priv_phys_rec` is dedicated cleanly to `rec_by_task` and `drop_onpol_pairs`!
        rec_idx_set = {i for i, t in enumerate(trajs) if t.branch == 'priv_phys_rec'}
        if rec_idx_set:
            for tk_k in list(self.policy_by_task.keys()):
                arr = self.policy_by_task[tk_k]
                keep_m = np.array([int(r[0]) not in rec_idx_set for r in arr], dtype=bool)
                if keep_m.any():
                    self.policy_by_task[tk_k] = arr[keep_m]
        self.rec_by_task = {
            t: np.asarray(v, dtype=np.int32) for t, v in self.rec_by_task.items() if len(v) > 0
        }
        self.drop_onpol_pairs = np.asarray(self.drop_onpol_pairs, dtype=np.int32) if self.drop_onpol_pairs else np.zeros((0, 4), np.int32)
        self.onpol_pairs = np.asarray(self.onpol_pairs, dtype=np.int32) if self.onpol_pairs else np.zeros((0, 4), np.int32)
        print(f"[RoboTwinCFPIDataset] trajs={len(trajs)} wm_all={len(self.wm_all)} cf_bifurc={len(self.cf_bifurc)} "
              f"inmanifold_onpol_pairs={len(self.onpol_pairs)} drop_pairs={len(self.drop_onpol_pairs)} "
              f"rec_sizes={{t: len(v) for t, v in self.rec_by_task.items()}}", flush=True)

    def collate(self, items, device, rng=None, augment=False, keep_clean_copy=False,
                multi_stride=True, fixed_exec_wp=None, include_futures=True, include_cf_bridge=False):
        out = super().collate(
            items, device, rng=rng, augment=False, keep_clean_copy=keep_clean_copy,
            multi_stride=multi_stride, fixed_exec_wp=fixed_exec_wp,
            include_futures=include_futures, include_cf_bridge=include_cf_bridge,
        )
        if augment:
            apply_mat_safe_3d_dr_(out, keep_clean_future=True)
            _apply_fingertip_and_target_safe_dino_aug_(out)
        return out

    def sample_onpol_bridge(self, batch_size: int, rng, device, use_drop_pool: bool = False):
        pool = self.drop_onpol_pairs if use_drop_pool else self.onpol_pairs
        if len(pool) < 4:
            return None
        prs = pool[rng.integers(0, len(pool), size=batch_size)]
        # Keep `fixed_exec_wp=2, multi_stride=False` so `bw['act']` (`a_rec`) and `a_fail` share exact stride `dt=0.50`!
        bw = self.collate([(int(iw), int(fw)) for iw, fw, _, _ in prs], device, rng=rng,
                          augment=True, multi_stride=False, fixed_exec_wp=2, include_futures=False)
        a_fail = np.stack([self.trajs[int(il)].chunks[int(fl)] for _, _, il, fl in prs], axis=0).astype(np.float32)
        bw['act_bad'] = torch.from_numpy(a_fail).to(device, non_blocking=True)
        return bw


class BranchRolloutPoolCFPIRT:
    def __init__(self, pt_path: Path):
        d = torch.load(pt_path, map_location='cpu', weights_only=False)
        self.data = d
        self.N = int(d['task_id'].shape[0])

    def sample(self, batch_size: int, rng, device, augment: bool = False) -> dict:
        idx = torch.as_tensor(rng.integers(0, self.N, size=batch_size), dtype=torch.long)
        out = {}
        for k, v in self.data.items():
            sub = v[idx].clone()
            if sub.dtype == torch.float16:
                sub = sub.float()
            out[k] = sub.to(device, non_blocking=True)
        if augment:
            out['pc0'][..., :3].add_(torch.randn_like(out['pc0'][..., :3]) * 0.002)
            _apply_fingertip_and_target_safe_dino_aug_(out)
        return out


def sample_policy_cfpi_rt(ds: RoboTwinCFPIDataset, batch_size: int, rng, device,
                          augment=True, fixed_exec_wp=None, include_cf_bridge=False, rec_share: float = 0.0):
    weights = {'handover_block': 0.27, 'stack_blocks_two': 0.25, 'place_shoe': 0.24, 'stamp_seal': 0.24}
    avail = [t for t in POLICY_TASKS_4 if t in ds.policy_by_task]
    w_sum = sum(weights[t] for t in avail)
    items, is_rec_flags, rem = [], [], batch_size
    has_rec = bool(getattr(ds, 'rec_by_task', None)) and augment and (rec_share > 0.0)
    for idx_t, t in enumerate(avail):
        k = rem if idx_t == len(avail) - 1 else int(round(batch_size * weights[t] / w_sum))
        rem -= k
        k_eff = max(k, 1)
        if has_rec and (t in ds.rec_by_task) and len(ds.rec_by_task[t]) >= 4:
            k_rec = int(round(k_eff * rec_share))
            k_gen = max(k_eff - k_rec, 0)
            r_pool = ds.rec_by_task[t]
            items.extend(r_pool[rng.integers(0, len(r_pool), size=k_rec)].tolist())
            is_rec_flags.extend([1.0] * k_rec)
            if k_gen > 0:
                pool = ds.policy_by_task[t]
                items.extend(pool[rng.integers(0, len(pool), size=k_gen)].tolist())
                is_rec_flags.extend([0.0] * k_gen)
        else:
            pool = ds.policy_by_task[t]
            items.extend(pool[rng.integers(0, len(pool), size=k_eff)].tolist())
            is_rec_flags.extend([0.0] * k_eff)
    items = items[:batch_size]
    is_rec_t = torch.tensor(is_rec_flags[:batch_size], dtype=torch.float32, device=device)
    b = ds.collate(items, device, rng=rng, augment=augment, multi_stride=(fixed_exec_wp is None),
                   fixed_exec_wp=fixed_exec_wp, include_futures=False, include_cf_bridge=include_cf_bridge)
    b['is_rec'] = is_rec_t
    if augment:
        st0 = b['st0']
        B, T, _ = st0.shape
        st0[..., :14].add_(torch.randn((B, 1, 14), device=device) * 0.007 + torch.randn((B, T, 14), device=device) * 0.003)
        st0[..., 14:28].add_(torch.randn((B, T, 14), device=device) * 0.035)
    return b


def sample_recovery_only_rt(ds: RoboTwinCFPIDataset, batch_size: int, rng, device):
    """Sample 100% pure settled/dropped-object recovery trajectories (`priv_phys_rec`) across all available tasks."""
    weights = {'handover_block': 0.30, 'stamp_seal': 0.32, 'place_shoe': 0.24, 'stack_blocks_two': 0.14}
    avail = [t for t in POLICY_TASKS_4 if t in ds.rec_by_task and len(ds.rec_by_task[t]) >= 2]
    w_sum = sum(weights[t] for t in avail)
    items, rem = [], batch_size
    for idx_t, t in enumerate(avail):
        k = rem if idx_t == len(avail) - 1 else int(round(batch_size * weights[t] / w_sum))
        rem -= k
        r_pool = ds.rec_by_task[t]
        items.extend(r_pool[rng.integers(0, len(r_pool), size=max(k, 1))].tolist())
    items = items[:batch_size]
    b = ds.collate(items, device, rng=rng, augment=True, multi_stride=False, fixed_exec_wp=3,
                   include_futures=False, include_cf_bridge=False)
    st0 = b['st0']
    B, T, _ = st0.shape
    st0[..., :14].add_(torch.randn((B, 1, 14), device=device) * 0.007 + torch.randn((B, T, 14), device=device) * 0.003)
    st0[..., 14:28].add_(torch.randn((B, T, 14), device=device) * 0.035)
    return b


def rt_cfpi_stage1_step(model: CFPIJEPARoboTwinPolicy, ds: RoboTwinCFPIDataset,
                        br_pool: BranchRolloutPoolCFPIRT, rng, device, batch_size: int):
    b = ds.sample_wm(batch_size, rng, device)
    z_wm = model.encoder.slot_enc(b['pc0'], b['dg0'], b['dc0'], b['st0'], b['task_id'], b['dt_stride'], drop_wrist_prob=0.0)
    cur_r = model.current_fut_repr(z_wm)
    mu_psi, sigma_psi, prec_t, carry_0 = model.belief_filter(b['pc0'], b['st0'])
    f_jepa, f_phys, u_out, u_info = model.world.predict(
        z_wm, cur_r, mu_psi, sigma_psi, b['act'], b['task_id'], b['dt_stride']
    )
    p_cur = model.norm_phys(b['phys_cur'])
    p_fut = model.norm_phys(b['phys_fut'])

    f_targ, z_fut_list = model.encode_target_horizons(b['pc_f'], b['dg_f'], b['dc_f'], b['st_f'], b['task_id'], return_zh=True)
    with torch.no_grad():
        z_clean = model.target_encoder(b['pc0_clean'], b['dg0_clean'], b['dc0_clean'], b['st0_clean'], b['task_id'], b['dt_stride'])
    l_inv = (1.0 - F.cosine_similarity(z_wm, z_clean, dim=-1)).mean()

    S = model.num_slots
    mu_1, sig_1, _, _ = model.belief_filter(
        b['pc_f'][0], b['st_f'][0], belief_carry=carry_0,
        f_cur=f_targ[:, :S].detach(), f_pred_prev=f_jepa[:, :S].detach(),
        prev_cmd=b['act'][:, :2].mean(dim=1).detach(),
    )
    l_phys_bel = 0.5 * (
        model.belief_filter.physics_grounding_loss(mu_psi, sigma_psi, b['phys_params'])
        + model.belief_filter.physics_grounding_loss(mu_1, sig_1, b['phys_params'])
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
        + 0.35 * l_inv + 0.32 * l_phys_bel + 0.45 * l_orth + 0.05 * vicreg_loss(z_wm)
    )

    # Outcome-equivalence & bifurcation + optimal anchor
    win_m = b['fast_win'] > 0.5
    if not win_m.any():
        win_m = b['labels'][:, 0] > 0.5
    u_star, v_logit = model.world.optimal_anchor(z_wm.detach(), mu_psi.detach(), sigma_psi.detach(), b['task_id'], b['dt_stride'])
    l_dec = 0.5 * F.binary_cross_entropy_with_logits(v_logit, b['labels'][:, 0])
    if win_m.any():
        l_dec = l_dec + F.smooth_l1_loss(u_star[win_m], u_targ[win_m])

    cf_bs = max(batch_size // 2, 16)
    if len(ds.cf_equiv) >= 8:
        e1, e2 = ds.sample_pairs(ds.cf_equiv, cf_bs // 2, rng, device)
        ze = model.encoder.slot_enc(e1['pc0'], e1['dg0'], e1['dc0'], e1['st0'], e1['task_id'], e1['dt_stride'])
        ce = model.current_fut_repr(ze)
        me, se, _, _ = model.belief_filter(e1['pc0'], e1['st0'])
        _, _, uo1, _ = model.world.predict(ze, ce, me, se, e1['act'], e1['task_id'], e1['dt_stride'])
        _, _, uo2, _ = model.world.predict(ze, ce, me, se, e2['act'], e2['task_id'], e2['dt_stride'])
        l_dec = l_dec + 0.8 * F.smooth_l1_loss(uo1, uo2)

    l_rank = torch.tensor(0.0, device=device)
    if len(ds.cf_bifurc) >= 8:
        w1, l2 = ds.sample_pairs(ds.cf_bifurc, cf_bs, rng, device)
        zw = model.encoder.slot_enc(w1['pc0'], w1['dg0'], w1['dc0'], w1['st0'], w1['task_id'], w1['dt_stride'])
        cw = model.current_fut_repr(zw)
        mw, sw_b, _, _ = model.belief_filter(w1['pc0'], w1['st0'])
        fw, _, uw, ui_w = model.world.predict(zw, cw, mw, sw_b, w1['act'], w1['task_id'], w1['dt_stride'])
        fl, _, ul, ui_l = model.world.predict(zw, cw, mw, sw_b, l2['act'], w1['task_id'], l2['dt_stride'])
        tw = model.encode_target_horizons(w1['pc_f'], w1['dg_f'], w1['dc_f'], w1['st_f'], w1['task_id'])
        tl = model.encode_target_horizons(l2['pc_f'], l2['dg_f'], l2['dc_f'], l2['st_f'], l2['task_id'])
        l_dec = l_dec + F.smooth_l1_loss(fw - fl, tw - tl)
        u_dist = (uw - ul).norm(dim=-1).mean(dim=-1)
        u_st_cf, _ = model.world.optimal_anchor(zw.detach(), mw.detach(), sw_b.detach(), w1['task_id'], w1['dt_stride'])
        d_pos = (1.0 - F.cosine_similarity(u_st_cf, uw.detach(), dim=-1)).mean(dim=-1)
        d_neg = (1.0 - F.cosine_similarity(u_st_cf, ul.detach(), dim=-1)).mean(dim=-1)
        l_dec = l_dec + 0.7 * F.relu(1.10 - u_dist).mean() + 0.6 * F.relu(0.22 + d_pos - d_neg).mean()

        dq_w = model.world.evaluate_decision_quantities(zw.detach(), mw.detach(), sw_b.detach(), fw, cw.detach(), uw, ui_w, w1['task_id'])
        dq_l = model.world.evaluate_decision_quantities(zw.detach(), mw.detach(), sw_b.detach(), fl, cw.detach(), ul, ui_l, w1['task_id'])
        l_rank = F.softplus(1.0 - 3.2 * (dq_w['q_ens'][..., :3].mean(dim=(1, 2)) - dq_l['q_ens'][..., :3].mean(dim=(1, 2)))).mean()

    # TD Bellman + general alignment/regret priors (`stamp_seal == task_id 3` has `regret=0, align=0.36`)
    with torch.no_grad():
        dt_c = torch.full((b['task_id'].shape[0],), 0.50, device=device)
        v_futs, fut_dp = [], []
        for hi in range(4):
            zh_t = z_fut_list[hi]
            mh, sh, pfh, _ = model.belief_filter(b['pc_f'][hi], b['st_f'][hi])
            fut_dp.append((pfh - prec_t).clamp(0.0, 4.0))
            if hi < 3:
                _, vl_h = model.world.optimal_anchor(zh_t, mh, sh, b['task_id'], dt_c)
                v_futs.append(torch.sigmoid(vl_h))
        y_td = (0.65 * b['labels'][:, 0:1].expand(-1, 3) + 0.35 * torch.stack(v_futs, dim=-1)).clamp(0.0, 1.0)
        targ_dp = torch.stack(fut_dp, dim=1)
        d_goal_gen = b['phys_cur'][:, 14:17].norm(dim=-1)
        is_stamp_gen = (b['task_id'] == 3)
        near_rel_gen = (d_goal_gen < 0.075) | is_stamp_gen
        gen_aln_targ = torch.where(is_stamp_gen, torch.full_like(d_goal_gen, 0.36),
                                   torch.where(d_goal_gen < 0.075, torch.full_like(d_goal_gen, 0.28), torch.full_like(d_goal_gen, 0.04)))

    dq_gen = model.world.evaluate_decision_quantities(
        z_wm.detach(), mu_psi.detach(), sigma_psi.detach(), f_jepa.detach(), cur_r.detach(),
        u_out.detach(), u_info.detach(), b['task_id'],
    )
    E = dq_gen['q_ens'].shape[1]
    l_td = (
        F.binary_cross_entropy_with_logits(dq_gen['q_ens'][..., :3], y_td.unsqueeze(1).expand(-1, E, -1))
        + 0.25 * F.binary_cross_entropy_with_logits(dq_gen['q_ens'][..., 3:4], b['labels'][:, 1:2].unsqueeze(1).expand(-1, E, -1))
        + 0.25 * F.smooth_l1_loss(dq_gen['q_ens'][..., 4:5], b['labels'][:, 2:3].unsqueeze(1).expand(-1, E, -1))
        + 0.25 * F.smooth_l1_loss(dq_gen['delta_prec'], targ_dp)
        + 0.45 * F.smooth_l1_loss(dq_gen['align_cost'], gen_aln_targ)
        + 0.45 * (dq_gen['regret_psi'][near_rel_gen].pow(2).mean() if near_rel_gen.any() else 0.0)
    )

    # --- Part B: 6-Branch Regret-Labeled Counterfactual Supervision (`fit_rt_cfpi_branches.pt`) ---
    br_bs = min(batch_size, 32)
    br = br_pool.sample(br_bs, rng, device, augment=True)
    dt_b = torch.full((br_bs,), 0.50, device=device)
    zb = model.encoder.slot_enc(br['pc0'], br['dg0'], br['dc0'], br['st0'], br['task_id'], dt_b, drop_wrist_prob=0.0)
    cb = model.current_fut_repr(zb)
    mb, sb, _, carry_b = model.belief_filter(br['pc0'], br['st0'])
    # Mix 50% neutral pre-probe prior `(0, 1)` with 50% filter belief so world model & VoI heads match test-time pre-probe & post-probe distributions
    use_pre0 = (torch.rand((br_bs, 1), device=device) < 0.50).to(mb.dtype)
    mb_w = (1.0 - use_pre0) * mb
    sb_w = use_pre0 * torch.ones_like(sb) + (1.0 - use_pre0) * sb

    f_nom, p_nom, uo_nom, ui_nom = model.world.predict(zb, cb, mb_w, sb_w, br['a_nom'], br['task_id'], dt_b)
    f_prb, p_prb, uo_prb, ui_prb = model.world.predict(zb, cb, mb_w, sb_w, br['a_probe'], br['task_id'], dt_b)
    f_opt, _, uo_opt, ui_opt = model.world.predict(zb, cb, mb_w, sb_w, br['a_win_opt'], br['task_id'], dt_b)

    t_f2_nom, _ = model.encode_single_target(br['pc_f2_nom'], br['dg_f2_nom'], br['dc_f2_nom'], br['st_f2_nom'], br['task_id'])
    t_f2_prb, _ = model.encode_single_target(br['pc_f2_prb'], br['dg_f2_prb'], br['dc_f2_prb'], br['st_f2_prb'], br['task_id'])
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
    targ_sw = (F.relu(y_op4 - y_reo2) + 1.5 * F.relu(br['slip_k2'] - br['slip_k4']) + 0.12 * low_mu_f * br['qdot_jump']).clamp(0.0, 0.45)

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
        l_payoff = l_payoff + 0.50 * F.relu(0.03 - (dq_prb['dv_causal_info'][info_better] - dq_nom['dv_causal_info'][info_better])).mean()

    u_st_b, vl_b = model.world.optimal_anchor(zb.detach(), mb.detach(), sb.detach(), br['task_id'], dt_b)
    l_br_star = 0.5 * F.binary_cross_entropy_with_logits(vl_b, yv.max(-1).values) + 0.5 * F.smooth_l1_loss(u_st_b, uo_opt.detach())

    total = l_dyn + 1.0 * l_dec + 0.6 * l_td + 0.85 * l_rank + 0.75 * l_phys_br + 0.8 * l_br_dyn + 1.2 * l_q_br + 1.5 * l_payoff + l_br_star
    return total, {
        'dyn': round(l_dyn.item(), 4), 'orth': round(l_orth.item(), 5),
        'q_br': round(l_q_br.item(), 4), 'pay': round(l_payoff.item(), 4), 'p_bel': round(l_phys_br.item(), 4),
    }


def calibrate_rt_cfpi_heads(model: CFPIJEPARoboTwinPolicy, ds: RoboTwinCFPIDataset,
                            br_pool: BranchRolloutPoolCFPIRT, device, steps: int = 1100):
    """Unbiased post-Stage-1 payoff, regret, Q-value, & JEPA Counterfactual Failure-Regime calibration."""
    model.eval()
    head_p = []
    for m in (
        model.world.horizon_payoff_head, model.world.probe_voi_head,
        model.world.regret_head, model.world.align_cost_head,
        model.world.q_heads, model.world.star_v_head, model.world.cf_regime_head,
    ):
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
            zw = model.wm_encoder(br['pc0'], br['dg0'], br['dc0'], br['st0'], br['task_id'], dt, drop_wrist_prob=0.0)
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
        y_op4, y_op3, y_res2, y_reo2, y_pmk2, y_prl2 = yv[:, 0], yv[:, 1], yv[:, 2], yv[:, 3], yv[:, 4], yv[:, 5]
        low_mu = (br['phys_params'][:, 1] < 0.45).float()
        targ_sw = (F.relu(y_op4 - y_reo2) + 1.4 * F.relu(br['slip_k2'] - br['slip_k4']) + 0.10 * low_mu * br['qdot_jump']).clamp(0.0, 0.45)
        dqn = model.world.evaluate_decision_quantities(zw, mp, sp, fn, cr, uon, uin, br['task_id'])
        dqp = model.world.evaluate_decision_quantities(zw, mp0, sp0, fp, cr, uop, uip, br['task_id'])
        E = dqn['q_ens'].shape[1]
        y_qn = torch.stack([y_reo2, y_op3, y_op4], dim=-1)
        loss = (
            F.smooth_l1_loss(dqn['dv_resamp'], (y_res2 - y_op4).clamp(-0.45, 0.45))
            + F.smooth_l1_loss(dqn['dv_obs'], (y_reo2 - y_res2).clamp(-0.45, 0.45))
            + F.smooth_l1_loss(dqn['r_switch'], targ_sw)
            + F.smooth_l1_loss(dqp['dv_mech'], (y_pmk2 - y_reo2).clamp(-0.35, 0.40))
            + 1.35 * F.smooth_l1_loss(dqp['dv_causal_info'], (y_prl2 - y_pmk2).clamp(-0.35, 0.40))
            + 1.20 * F.smooth_l1_loss(dqp['regret_psi'], br['regret_psi'])
            + 1.20 * F.smooth_l1_loss(dqn['align_cost'], br['align_cost'])
            + 0.40 * F.binary_cross_entropy_with_logits(dqn['q_ens'][..., :3], y_qn.unsqueeze(1).expand(-1, E, -1))
        )

        # Calibrate `q_heads` & `cf_regime_head` action-counterfactually on dropped-object failure (`a_fail -> 1`)
        # vs recovery on the EXACT SAME state (`a_rec -> 0`) vs clean in-manifold (`a_cln -> 0`)!
        onp_b = ds.sample_onpol_bridge(32, rng, device, use_drop_pool=True)
        clean_b = sample_policy_cfpi_rt(ds, 32, rng, device, augment=False, rec_share=0.0)
        if onp_b is not None:
            No = onp_b['act'].shape[0]
            Nc = clean_b['act'].shape[0]
            with torch.no_grad():
                z_o = model.wm_encoder(onp_b['pc0'], onp_b['dg0'], onp_b['dc0'], onp_b['st0'], onp_b['task_id'], onp_b['dt_stride'], drop_wrist_prob=0.0)
                cr_o = model.current_fut_repr(z_o)
                mz_o = torch.zeros((No, model.belief_dim), device=device)
                so_o = torch.ones((No, model.belief_dim), device=device)
                f_fail, _, uo_fail, ui_fail = model.world.predict(z_o, cr_o, mz_o, so_o, onp_b['act_bad'], onp_b['task_id'], onp_b['dt_stride'])
                f_rec, _, uo_rec, ui_rec = model.world.predict(z_o, cr_o, mz_o, so_o, onp_b['act'], onp_b['task_id'], onp_b['dt_stride'])
                ust_o, _ = model.world.optimal_anchor(z_o, mz_o, so_o, onp_b['task_id'], onp_b['dt_stride'])

                z_c = model.wm_encoder(clean_b['pc0'], clean_b['dg0'], clean_b['dc0'], clean_b['st0'], clean_b['task_id'], clean_b['dt_stride'], drop_wrist_prob=0.0)
                cr_c = model.current_fut_repr(z_c)
                mz_c = torch.zeros((Nc, model.belief_dim), device=device)
                so_c = torch.ones((Nc, model.belief_dim), device=device)
                f_cln, _, uo_cln, ui_cln = model.world.predict(z_c, cr_c, mz_c, so_c, clean_b['act'], clean_b['task_id'], clean_b['dt_stride'])
                ust_c, _ = model.world.optimal_anchor(z_c, mz_c, so_c, clean_b['task_id'], clean_b['dt_stride'])

            _, vl_o = model.world.optimal_anchor(z_o, mz_o, so_o, onp_b['task_id'], onp_b['dt_stride'])
            _, vl_c = model.world.optimal_anchor(z_c, mz_c, so_c, clean_b['task_id'], clean_b['dt_stride'])
            dq_fail = model.world.evaluate_decision_quantities(z_o, mz_o, so_o, f_fail, cr_o, uo_fail, ui_fail, onp_b['task_id'])
            dq_rec = model.world.evaluate_decision_quantities(z_o, mz_o, so_o, f_rec, cr_o, uo_rec, ui_rec, onp_b['task_id'])
            dq_cln = model.world.evaluate_decision_quantities(z_c, mz_c, so_c, f_cln, cr_c, uo_cln, ui_cln, clean_b['task_id'])

            l_q_onp = (
                0.45 * F.binary_cross_entropy_with_logits(dq_fail['q_ens'][..., :3], torch.zeros_like(dq_fail['q_ens'][..., :3]))
                + 0.45 * F.binary_cross_entropy_with_logits(dq_rec['q_ens'][..., :3], torch.ones_like(dq_rec['q_ens'][..., :3]))
                + 0.35 * F.binary_cross_entropy_with_logits(dq_cln['q_ens'][..., :3], torch.ones_like(dq_cln['q_ens'][..., :3]))
                + 0.25 * F.binary_cross_entropy_with_logits(vl_o, torch.ones_like(vl_o) * 0.90)
            )
            st_o_last = onp_b['st0'][:, -1]
            st_c_last = clean_b['st0'][:, -1]
            tcp_far_o = ((st_o_last[:, 28:31] - st_o_last[:, 35:38]).norm(dim=-1) > 0.22)
            is_open_drop = (st_o_last[:, 42:44].amin(dim=-1) > 0.68) & (st_o_last[:, 44] >= 0.32) & (st_o_last[:, 44] <= 0.62)
            not_rend_ho = (onp_b['task_id'] != 0) | tcp_far_o
            y_reg_pos = (is_open_drop & not_rend_ho).float()
            ql_fail = torch.sigmoid(dq_fail['q_ens'][..., :3]).mean(dim=1).detach()
            ql_rec = torch.sigmoid(dq_rec['q_ens'][..., :3]).mean(dim=1).detach()
            ql_cln = torch.sigmoid(dq_cln['q_ens'][..., :3]).mean(dim=1).detach()
            reg_log_fail = model.world.predict_cf_regime_logit(z_o, onp_b['task_id'], ust_o.detach(), uo_fail, ql_fail, vl_o.detach(), st_o_last)
            reg_log_rec = model.world.predict_cf_regime_logit(z_o, onp_b['task_id'], ust_o.detach(), uo_rec, ql_rec, vl_o.detach(), st_o_last)
            reg_log_neg = model.world.predict_cf_regime_logit(z_c, clean_b['task_id'], ust_c.detach(), uo_cln, ql_cln, vl_c.detach(), st_c_last)
            l_reg = (
                F.binary_cross_entropy_with_logits(reg_log_fail, y_reg_pos)
                + 0.85 * F.binary_cross_entropy_with_logits(reg_log_rec, torch.zeros_like(reg_log_rec))
                + 1.15 * F.binary_cross_entropy_with_logits(reg_log_neg, torch.zeros_like(reg_log_neg))
            )
            loss = loss + l_q_onp + 0.90 * l_reg

        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    for p in head_p:
        p.requires_grad_(False)


def _encode_policy_train_rt(model: CFPIJEPARoboTwinPolicy, pc, dg, dc, st, task_id, dt_stride, use_wm: bool = True):
    with torch.no_grad():
        z_pol, z_wm, _, _ = model._encode_obs((pc, dg, dc, st), task_id, dt_stride, use_wm=use_wm)
    return z_pol, z_wm


def _configure_stage2_trainable_rt(model: CFPIJEPARoboTwinPolicy, lr: float):
    """Keep clean `aux_best.pt` encoder + DiT trunk 100% frozen (zero manifold drift!) and train CFPI policy improver."""
    cfpi_p = []
    for n, p_x in model.named_parameters():
        p_x.requires_grad_(False)
        if n.startswith(('dit.cfpi_adapter.', 'dit.tau_riem.', 'dit.riem_', 'bcp_head.')):
            p_x.requires_grad_(True)
            cfpi_p.append(p_x)
    opt = torch.optim.AdamW(cfpi_p, lr=lr, weight_decay=1e-4)
    return opt, cfpi_p


def train_clockfree_recovery_flow_rt(model: CFPIJEPARoboTwinPolicy, aux_weights: dict,
                                     ds: RoboTwinCFPIDataset, rng, device, use_amp: bool,
                                     steps: int = 3600, batch_size: int = 48, lr: float = 1.5e-4):
    """Stage-2B: Train Clock-Deconfounded Counterfactual Drop-Recovery Flow (`model.rec_branch`)
    exclusively on verified `priv_phys_rec` recovery trajectories (zero normal-data dilution)."""
    if not getattr(ds, 'rec_by_task', None):
        return
    model.init_recovery_flow_from_aux(aux_weights)
    rec_p = list(model.rec_branch.parameters())
    for p_r in rec_p:
        p_r.requires_grad_(True)
    model.rec_branch.train()
    ema_rec = copy.deepcopy(model.rec_branch).eval()
    for p_e in ema_rec.parameters():
        p_e.requires_grad_(False)
    opt_r = torch.optim.AdamW(rec_p, lr=lr, weight_decay=1e-4)
    sch_r = _make_warmup_cosine(opt_r, steps, warmup_steps=250)
    t_r0 = time.time()
    for step in range(1, steps + 1):
        opt_r.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            b = sample_recovery_only_rt(ds, batch_size, rng, device)
            B = b['act'].shape[0]
            dt_r = torch.full((B,), 0.75, device=device, dtype=torch.float32)
            z_ctx = model.rec_branch.encode_ctx(b['pc0'], b['dg0'], b['dc0'], b['st0'], b['task_id'], dt_r)
            eps = torch.randn_like(b['act'])
            tau = torch.rand(B, device=device)
            x_t = (1.0 - tau[:, None, None]) * b['act'] + tau[:, None, None] * eps
            v_pred = model.rec_branch.forward_vel(x_t, tau, z_ctx, dt_r)
            loss_r = _weighted_action_loss(v_pred, b['act'] - eps, b['act'], b['st0'])
        loss_r.backward()
        torch.nn.utils.clip_grad_norm_(rec_p, 2.0)
        opt_r.step(); sch_r.step()
        update_ema_weights(ema_rec, model.rec_branch, decay=min(0.995, (1.0 + step) / (10.0 + step)))
        if step % 900 == 0 or step == steps:
            print(f"[RT-CFPI] stage2B-rec_flow {step}/{steps} loss={loss_r.item():.4f} ({time.time()-t_r0:.0f}s)", flush=True)
    model.rec_branch.load_state_dict(ema_rec.state_dict(), strict=True)
    for p_r in model.rec_branch.parameters():
        p_r.requires_grad_(False)
    model.rec_branch.eval()
    model.rec_flow_ready.fill_(True)


def rt_cfpi_stage2_step(model: CFPIJEPARoboTwinPolicy, ref_dit: nn.Module, ds: RoboTwinCFPIDataset,
                        br_pool: BranchRolloutPoolCFPIRT, rng, device, batch_size: int):
    """JEPA Counterfactual Policy Improvement Stage-2:
      1. JEPA Quotient-Subspace Advantage-Weighted Flow Matching (`L_J_AWFM`) + JEPA-Gated Clean Anchor,
      2. On-Policy Failure-to-Recovery Counterfactual Bridge Redirection (`L_CF_Bridge`),
      3. Differentiable In-Training JEPA World-Model Rollout Policy Gradient (`L_JEPA_PG`),
      4. Vanishing SPD Riemannian Metric (`L_Riem`) & `BCP`.
    """
    model.encoder.slot_enc.eval(); model.wm_encoder.eval(); model.world.eval(); model.belief_filter.eval()
    arm_mask = model.arm_mask.to(device)
    S = model.num_slots

    b = sample_policy_cfpi_rt(ds, batch_size, rng, device, augment=True, include_cf_bridge=True)
    Bb = min(batch_size // 2, 24)
    br = br_pool.sample(Bb, rng, device, augment=True)
    B = b['act'].shape[0]
    dt_br_in = torch.full((Bb,), 0.50, device=device)

    zp_g, zw_g = _encode_policy_train_rt(model, b['pc0'], b['dg0'], b['dc0'], b['st0'], b['task_id'], b['dt_stride'], use_wm=True)
    zp_b, zw_b = _encode_policy_train_rt(model, br['pc0'], br['dg0'], br['dc0'], br['st0'], br['task_id'], dt_br_in, use_wm=True)
    zp_p2, zw_p2 = _encode_policy_train_rt(model, br['pc_f2_prb'], br['dg_f2_prb'], br['dc_f2_prb'], br['st_f2_prb'], br['task_id'], dt_br_in, use_wm=True)

    with torch.no_grad():
        cc_g = model.compute_contact_cue(b['pc0'], b['st0'])
        cc_b = model.compute_contact_cue(br['pc0'], br['st0'])
        cc_p2 = model.compute_contact_cue(br['pc_f2_prb'], br['st_f2_prb'])
        mp_raw_g, sp_raw_g, _, _ = model.belief_filter(b['pc0'], b['st0'])
        ph_raw_g = model.belief_filter.phys_probe_mean(mp_raw_g.float()).to(zp_g.dtype)
        cr_g = model.current_fut_repr(zw_g)
        qd_g = model._extract_qdot_prev(b['st0'])

        use_ident_g = ((torch.rand((B,), device=device) < 0.55) & ((b['phys_params'][:, 1] < 0.50) | (b['phys_params'][:, 0] > 1.30))).float().view(B, 1)
        mp_g = use_ident_g * mp_raw_g
        sp_g = 1.0 - use_ident_g * (1.0 - sp_raw_g)
        ph_g = use_ident_g * ph_raw_g

        u_st_g, vl_g = model.world.optimal_anchor(zw_g.float(), mp_g.float(), sp_g.float(), b['task_id'], b['dt_stride'].float())
        fj_g, _, uo_g, ui_g = model.world.predict(zw_g.float(), cr_g.float(), mp_g.float(), sp_g.float(), b['act'].float(), b['task_id'], b['dt_stride'].float())
        dq_g = model.world.evaluate_decision_quantities(zw_g.float(), mp_g.float(), sp_g.float(), fj_g, cr_g.float(), uo_g, ui_g, b['task_id'])
        q_g = torch.sigmoid(dq_g['q_ens'][..., :3]).mean(dim=(1, 2))
        v_g = torch.sigmoid(vl_g)
        d_u = (uo_g - u_st_g).norm(dim=-1).mean(dim=-1)
        adv_jepa = (q_g - v_g) + 0.45 * (d_u.mean() - d_u) + 0.30 * b['fast_win'] + 0.35 * b['is_rec']
        w_jepa_g = torch.exp(adv_jepa / 0.36).clamp(0.45, 3.20).detach()

        mp_b0, sp_b0, _, carry_b = model.belief_filter(br['pc0'], br['st0'])
        cr_b = model.current_fut_repr(zw_b)
        qd_b = model._extract_qdot_prev(br['st0'])
        f_prb_0, _, _, _ = model.world.predict(zw_b, cr_b, mp_b0, sp_b0, br['a_probe'], br['task_id'], dt_br_in)

        cr_p2 = model.current_fut_repr(zw_p2)
        fin_p2 = cr_p2 - f_prb_0[:, :S]
        mp_p2, sp_p2, _, _ = model.belief_filter(
            br['pc_f2_prb'], br['st_f2_prb'], belief_carry=carry_b,
            f_cur=cr_p2, f_pred_prev=f_prb_0[:, :S], prev_cmd=br['a_probe'][:, :2].mean(dim=1),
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
    can_prb_br = (br['align_cost'] < 0.22) & (br['task_id'] != 3)
    use_probe = can_prb_br & ((y_prl2 > y_pmk2 + 0.015) | ((y_prl2 >= y_reo2) & (br['regret_psi'] > 0.08)))
    use_k2 = (~use_probe) & ((y_reo2 > y_op4 + 0.025) | (br['align_cost'] >= 0.22))
    use_k3 = (~use_probe) & (~use_k2) & (y_op3 > y_op4 + 0.02)
    k_br = torch.full((Bb,), 4, dtype=torch.long, device=device)
    k_br = torch.where(use_k3, torch.full_like(k_br, 3), k_br)
    k_br = torch.where(use_k2 | use_probe, torch.full_like(k_br, 2), k_br)
    p_br = use_probe.long()
    a_targ_br = torch.where(use_probe[:, None, None], br['a_probe'], br['a_win_opt'])
    dt_br = 0.25 * k_br.float()

    # Post-probe physics-specialized target re-origined to `st_f2_prb[-1, :14]`!
    a_phys_src = torch.where((br['phys_params'][:, 1] < 0.48)[:, None, None], br['a_opt_slip'], br['a_opt_nom'])
    a_post_raw = torch.cat([a_phys_src[:, 2:], a_phys_src[:, -1:].expand(-1, 2, -1)], dim=1)
    dq_shift = ((br['st_f2_prb'][:, -1:, :14] - br['st0'][:, -1:, :14]) / 0.75) * (arm_mask > 0.5).float().view(1, 1, -1)
    a_post_opt = (a_post_raw - dq_shift).clamp(-1.0, 1.0)
    k_p2 = torch.where(br['align_cost'] >= 0.22, torch.full((Bb,), 2, dtype=torch.long, device=device),
                       torch.full((Bb,), 3, dtype=torch.long, device=device))
    p_p2 = torch.zeros((Bb,), dtype=torch.long, device=device)
    dt_p2 = 0.25 * k_p2.float()

    k_gen = (b['dt_stride'] * 4.0).round().long().clamp(2, 4)
    p_gen = torch.zeros((B,), dtype=torch.long, device=device)

    act_all = torch.cat([b['act'], a_targ_br, a_post_opt], dim=0)
    st_all = torch.cat([b['st0'], br['st0'], br['st_f2_prb']], dim=0)
    zp_all = torch.cat([zp_g, zp_b, zp_p2], dim=0)
    mp_all = torch.cat([mp_g, mp_b_pre, mp_p2], dim=0)
    sp_all = torch.cat([sp_g, sp_b_pre, sp_p2], dim=0)
    ph_all = torch.cat([ph_g, ph_b_pre, ph_p2], dim=0)
    qd_all = torch.cat([qd_g, qd_b, qd_p2], dim=0)
    cc_all = torch.cat([cc_g, cc_b, cc_p2], dim=0)
    k_all = torch.cat([k_gen, k_br, k_p2], dim=0)
    p_all = torch.cat([p_gen, p_br, p_p2], dim=0)
    dt_all = torch.cat([b['dt_stride'], dt_br, dt_p2], dim=0)
    fin_all = torch.cat([torch.zeros((B + Bb, S, model.fut_dim), device=device), fin_p2], dim=0)
    w_br = (1.15 + 1.50 * (yv.max(-1).values - yv.mean(-1)).clamp(0.0, 0.8)).detach()
    w_p2 = (1.20 + 2.00 * (y_prl2 - y_pmk2).clamp(0.0, 0.6)).detach()
    w_all = torch.cat([w_jepa_g, w_br, w_p2], dim=0)

    # 1. JEPA Quotient-Advantage Weighted Flow Matching (`L_J_AWFM`) + JEPA-Gated Clean Anchor
    eps = torch.randn_like(act_all)
    tau = torch.rand(act_all.shape[0], device=device)
    x_t = (1.0 - tau[:, None, None]) * act_all + tau[:, None, None] * eps
    v_pred, dv_res = model.dit.forward_vel(
        x_t, tau, zp_all, dt_all, use_cfpi=True,
        mu_psi=mp_all, sigma_psi=sp_all, phys_hat=ph_all,
        k_mode=k_all, probe_flag=p_all, qdot_prev=qd_all, f_innov=fin_all, contact_cue=cc_all, return_res=True,
    )
    with torch.no_grad():
        v_ref_g = ref_dit.forward_base(x_t[:B], tau[:B], zp_g.detach(), b['dt_stride'])
        w_clean = (1.0 - b['is_rec']) * (q_g >= v_g - 0.04).float()
    loss_anchor = 0.20 * (w_clean * (v_pred[:B] - v_ref_g).pow(2).mean(dim=(1, 2))).mean()

    H = v_pred.shape[1]
    w_h = torch.linspace(1.6, 0.5, H, device=device, dtype=v_pred.dtype).view(1, H, 1).expand_as(v_pred).clone()
    q_g_st = st_all[:, -1, [42, 43]]
    a_g01 = 0.5 * (act_all[:, :, [6, 13]] + 1.0)
    trans = ((a_g01 - q_g_st.unsqueeze(1)).abs() > 0.18).to(v_pred.dtype)
    w_h[:, :, 6] *= (1.0 + 0.55 * trans[:, :, 0])
    w_h[:, :, 13] *= (1.0 + 0.55 * trans[:, :, 1])
    per_sample_fm = ((v_pred - (act_all - eps)).pow(2) * w_h).mean(dim=(1, 2))
    loss_awfm = (w_all * per_sample_fm).mean() / w_all.mean().clamp(min=0.5) + loss_anchor

    # 2. On-Policy Failure-to-Recovery Counterfactual Bridge Redirection (`L_CF_Bridge`)
    onp_b = ds.sample_onpol_bridge(max(batch_size // 2, 16), rng, device)
    src_b = onp_b if onp_b is not None else b
    Nb = min(src_b['act'].shape[0], max(batch_size // 2, 16))
    a_rec = src_b['act'][:Nb]
    a_fail = src_b['act_bad'][:Nb]
    dt_cb = src_b['dt_stride'][:Nb]
    k_cb = (dt_cb * 4.0).round().long().clamp(2, 4)
    p_cb = torch.zeros((Nb,), dtype=torch.long, device=device)
    zp_cb, zw_cb = _encode_policy_train_rt(model, src_b['pc0'][:Nb], src_b['dg0'][:Nb], src_b['dc0'][:Nb],
                                           src_b['st0'][:Nb], src_b['task_id'][:Nb], dt_cb, use_wm=True)
    with torch.no_grad():
        cc_cb = model.compute_contact_cue(src_b['pc0'][:Nb], src_b['st0'][:Nb])
        mp_cb_r, sp_cb_r, _, _ = model.belief_filter(src_b['pc0'][:Nb], src_b['st0'][:Nb])
        is_an_cb = ((src_b['phys_params'][:Nb, 1] < 0.50) | (src_b['phys_params'][:Nb, 0] > 1.30)).float().view(Nb, 1)
        mp_cb = is_an_cb * mp_cb_r
        sp_cb = 1.0 - is_an_cb * (1.0 - sp_cb_r)
        ph_cb = is_an_cb * model.belief_filter.phys_probe_mean(mp_cb_r.float()).to(zp_cb.dtype)
        cr_cb = model.current_fut_repr(zw_cb)
        qd_cb = model._extract_qdot_prev(src_b['st0'][:Nb])
        fj_rec_cb, _, uo_rec, ui_rec = model.world.predict(zw_cb.float(), cr_cb.float(), mp_cb.float(), sp_cb.float(), a_rec.float(), src_b['task_id'][:Nb], dt_cb.float())
        fj_fail_cb, _, uo_fail, ui_fail = model.world.predict(zw_cb.float(), cr_cb.float(), mp_cb.float(), sp_cb.float(), a_fail.float(), src_b['task_id'][:Nb], dt_cb.float())
        dq_r_cb = model.world.evaluate_decision_quantities(zw_cb.float(), mp_cb.float(), sp_cb.float(), fj_rec_cb, cr_cb.float(), uo_rec, ui_rec, src_b['task_id'][:Nb])
        dq_f_cb = model.world.evaluate_decision_quantities(zw_cb.float(), mp_cb.float(), sp_cb.float(), fj_fail_cb, cr_cb.float(), uo_fail, ui_fail, src_b['task_id'][:Nb])
        adv_cb = ((torch.sigmoid(dq_r_cb['q_ens'][..., :3]).mean((1, 2)) - torch.sigmoid(dq_f_cb['q_ens'][..., :3]).mean((1, 2))) / 0.18).clamp(0.0, 1.20)
        gamma_jepa = (adv_cb * torch.tanh((uo_rec - uo_fail).norm(dim=-1).mean(-1) / 0.35)).clamp(0.0, 1.0).detach()

    tau_cb = 0.20 + 0.62 * torch.rand(Nb, device=device)
    eta_cb = 0.25 + 0.50 * torch.rand((Nb, 1, 1), device=device)
    eps_cb = torch.randn_like(a_rec)
    a_corr = (1.0 - eta_cb) * a_rec + eta_cb * a_fail
    x_tilde = (1.0 - tau_cb[:, None, None]) * a_corr + tau_cb[:, None, None] * eps_cb
    v_targ_bridge = (a_rec - x_tilde) / tau_cb[:, None, None].clamp(min=0.18)
    v_bridge_pred = model.dit.forward_vel(
        x_tilde, tau_cb, zp_cb, dt_cb, use_cfpi=True,
        mu_psi=mp_cb, sigma_psi=sp_cb, phys_hat=ph_cb, k_mode=k_cb, probe_flag=p_cb, qdot_prev=qd_cb, contact_cue=cc_cb,
    )
    loss_bridge = (gamma_jepa * (v_bridge_pred - v_targ_bridge).pow(2).mean(dim=(1, 2))).mean()

    # 3. Differentiable In-Training JEPA World-Model Rollout Policy Gradient (`L_JEPA_PG`)
    Npg = min(20, B)
    tau_pg = 0.16 + 0.44 * torch.rand(Npg, device=device)
    x_pg = (1.0 - tau_pg[:, None, None]) * b['act'][:Npg] + tau_pg[:, None, None] * torch.randn_like(b['act'][:Npg])
    v_pg, dv_pg = model.dit.forward_vel(
        x_pg, tau_pg, zp_g[:Npg].detach(), b['dt_stride'][:Npg], use_cfpi=True,
        mu_psi=mp_g[:Npg], sigma_psi=sp_g[:Npg], phys_hat=ph_g[:Npg],
        k_mode=k_gen[:Npg], probe_flag=p_gen[:Npg], qdot_prev=qd_g[:Npg], contact_cue=cc_g[:Npg], return_res=True,
    )
    a0_pg_raw = x_pg + tau_pg[:, None, None] * v_pg
    a0_pg = a0_pg_raw.clamp(-1.0, 1.0) + 0.15 * (a0_pg_raw - a0_pg_raw.clamp(-1.0, 1.0))
    fj_pg, _, uo_pg, ui_pg = model.world.predict(
        zw_g[:Npg].float(), cr_g[:Npg].float(), mp_g[:Npg].float(), sp_g[:Npg].float(),
        a0_pg.float(), b['task_id'][:Npg], b['dt_stride'][:Npg].float(),
    )
    dq_pg = model.world.evaluate_decision_quantities(
        zw_g[:Npg].float(), mp_g[:Npg].float(), sp_g[:Npg].float(),
        fj_pg, cr_g[:Npg].float(), uo_pg, ui_pg, b['task_id'][:Npg],
    )
    q_pg = torch.sigmoid(dq_pg['q_ens'][..., :3]).mean(dim=(1, 2))
    non_rec_pg = (1.0 - b['is_rec'][:Npg])
    loss_jepa_pg = (
        0.85 * (uo_pg - u_st_g[:Npg].detach()).pow(2).mean()
        - 0.30 * q_pg.mean()
        + 0.012 * (non_rec_pg * dv_pg.float().pow(2).mean(dim=(1, 2))).mean()
    )

    # 4. Vanishing SPD Riemannian Metric + BCP
    n_cf = min(16, Nb)
    n_cl = min(8, B)
    tau_rm = 0.16 + 0.64 * torch.rand(n_cf + n_cl, device=device)
    a_rm_init = torch.cat([a_fail[:n_cf], b['act'][:n_cl]], dim=0)
    a_rm_ref = torch.cat([a_rec[:n_cf], b['act'][:n_cl]], dim=0)
    x_rm = (1.0 - tau_rm[:, None, None]) * a_rm_init + tau_rm[:, None, None] * torch.randn_like(a_rm_init)
    zp_rm = torch.cat([zp_cb[:n_cf].detach(), zp_g[:n_cl].detach()], dim=0)
    zw_rm = torch.cat([zw_cb[:n_cf], zw_g[:n_cl]], dim=0)
    mp_rm = torch.cat([mp_cb[:n_cf], mp_g[:n_cl]], dim=0)
    sp_rm = torch.cat([sp_cb[:n_cf], sp_g[:n_cl]], dim=0)
    ph_rm = torch.cat([ph_cb[:n_cf], ph_g[:n_cl]], dim=0)
    cr_rm = torch.cat([cr_cb[:n_cf], cr_g[:n_cl]], dim=0)
    qd_rm = torch.cat([qd_cb[:n_cf], qd_g[:n_cl]], dim=0)
    cc_rm = torch.cat([cc_cb[:n_cf], cc_g[:n_cl]], dim=0)
    tid_rm = torch.cat([src_b['task_id'][:n_cf], b['task_id'][:n_cl]], dim=0)
    dt_rm = torch.cat([dt_cb[:n_cf], b['dt_stride'][:n_cl]], dim=0)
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
        tau_rm, zp_rm, mp_rm, sp_rm, gd_rm['fb_sum'].to(x_rm.dtype), tcd_scale=0.12,
    )
    diff_bad = a_rm_ref[:n_cf] - gd_rm['a0'][:n_cf].to(a_rm_ref.dtype)
    d_u_star = diff_bad / diff_bad.norm(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    s_u = s_dir[:n_cf] / s_dir[:n_cf].norm(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    loss_riem = (
        0.55 * (1.0 - (s_u * d_u_star).sum(dim=(1, 2)).mean())
        + F.smooth_l1_loss(dv_rm[:n_cf], diff_bad.clamp(-0.26, 0.26))
        + 0.40 * dv_rm[n_cf:].pow(2).mean() + 0.02 * log_w.pow(2).mean()
    )
    loss_bcp = model.bcp_head.bcp_loss(zp_b.detach(), br['a_nom'], y_reo2, y_op3, y_op4, query_penalty=0.030)

    total = loss_awfm + 0.55 * loss_bridge + 0.25 * loss_jepa_pg + 0.45 * loss_riem + 0.35 * loss_bcp
    return total, {
        'awfm': round(loss_awfm.item(), 4),
        'brg': round(loss_bridge.item(), 4),
        'jpg': round(loss_jepa_pg.item(), 4),
        'riem': round(loss_riem.item(), 4),
    }


def rt_aawr_step(model: CFPIJEPARoboTwinPolicy, critic: PrivilegedAdvantageCriticRT,
                 ds: RoboTwinCFPIDataset, rng, device, batch_size: int):
    """Fair Matched-Resource `AAWR-Flow` Baseline (Penn PAL Lab 2025/2026 Asymmetric Privileged AWR on Flow Matching)."""
    model.encoder.slot_enc.eval()
    b_win = sample_policy_cfpi_rt(ds, batch_size, rng, device, augment=True, include_cf_bridge=True, rec_share=0.12)
    b_mix = ds.sample_wm(batch_size // 2, rng, device)
    zp_w, _ = _encode_policy_train_rt(model, b_win['pc0'], b_win['dg0'], b_win['dc0'], b_win['st0'], b_win['task_id'], b_win['dt_stride'], use_wm=False)
    zp_m, _ = _encode_policy_train_rt(model, b_mix['pc0'], b_mix['dg0'], b_mix['dc0'], b_mix['st0'], b_mix['task_id'], b_mix['dt_stride'], use_wm=False)
    with torch.no_grad():
        pn_w = model.norm_phys(b_win['phys_cur'])
        pn_m = model.norm_phys(b_mix['phys_cur'])
        cc_w = model.compute_contact_cue(b_win['pc0'], b_win['st0'])
        cc_m = model.compute_contact_cue(b_mix['pc0'], b_mix['st0'])

    # 1. Update Privileged Asymmetric Critic `(V_priv, Q_priv)` on mixed winning + failing trajectories
    y_m = b_mix['labels'][:, 0]
    v_pred_m = critic.forward_v(zp_m, pn_m, b_mix['phys_params'])
    q_pred_m = critic.forward_q(zp_m, pn_m, b_mix['phys_params'], b_mix['act'])
    q_pred_w = critic.forward_q(zp_w, pn_w, b_win['phys_params'], b_win['act'])
    q_pred_bad = critic.forward_q(zp_w, pn_w, b_win['phys_params'], b_win['act_bad'])
    loss_critic = (
        F.binary_cross_entropy_with_logits(v_pred_m, y_m)
        + F.binary_cross_entropy_with_logits(q_pred_m, y_m)
        + 0.5 * F.binary_cross_entropy_with_logits(q_pred_w, torch.ones_like(q_pred_w))
        + 0.5 * F.binary_cross_entropy_with_logits(q_pred_bad, torch.zeros_like(q_pred_bad))
    )

    # 2. Advantage-Weighted Flow Matching on identical `CFPIPolicyImproverAdapter` capacity (neutral belief prior, no JEPA!)
    with torch.no_grad():
        adv_w = torch.sigmoid(critic.forward_q(zp_w, pn_w, b_win['phys_params'], b_win['act'])) - \
                torch.sigmoid(critic.forward_v(zp_w, pn_w, b_win['phys_params']))
        adv_m = torch.sigmoid(critic.forward_q(zp_m, pn_m, b_mix['phys_params'], b_mix['act'])) - \
                torch.sigmoid(critic.forward_v(zp_m, pn_m, b_mix['phys_params']))
        w_w = torch.exp(adv_w / 0.30).clamp(0.40, 3.20)
        w_m = (torch.exp(adv_m / 0.30) * (0.15 + 0.85 * y_m)).clamp(0.10, 3.20)
        w_all = torch.cat([w_w, w_m], dim=0)

    act_all = torch.cat([b_win['act'], b_mix['act']], dim=0)
    zp_all = torch.cat([zp_w, zp_m], dim=0)
    st_all = torch.cat([b_win['st0'], b_mix['st0']], dim=0)
    dt_all = torch.cat([b_win['dt_stride'], b_mix['dt_stride']], dim=0)
    qd_all = model._extract_qdot_prev(st_all)
    Na = act_all.shape[0]
    mu_z = torch.zeros((Na, model.belief_dim), device=device, dtype=zp_all.dtype)
    sig_o = torch.ones((Na, model.belief_dim), device=device, dtype=zp_all.dtype)
    ph_z = torch.zeros((Na, 2), device=device, dtype=zp_all.dtype)
    km = (dt_all * 4.0).round().long().clamp(2, 4)
    pf = torch.zeros((Na,), dtype=torch.long, device=device)

    eps = torch.randn_like(act_all)
    tau = torch.rand(Na, device=device)
    x_t = (1.0 - tau[:, None, None]) * act_all + tau[:, None, None] * eps
    v_pred = model.dit.forward_vel(
        x_t, tau, zp_all, dt_all, use_cfpi=True,
        mu_psi=mu_z, sigma_psi=sig_o, phys_hat=ph_z, k_mode=km, probe_flag=pf,
        qdot_prev=qd_all, contact_cue=torch.cat([cc_w, cc_m], dim=0),
    )
    per_s = (v_pred - (act_all - eps)).pow(2).mean(dim=(1, 2))
    loss_actor = (w_all * per_s).mean() / w_all.mean().clamp(min=0.4)
    return loss_actor + 0.5 * loss_critic, {'aawr_act': round(loss_actor.item(), 4), 'crit': round(loss_critic.item(), 4)}


def rt_aux_sameres_step(model: CFPIJEPARoboTwinPolicy, ds: RoboTwinCFPIDataset, rng, device, batch_size: int):
    """Fair Matched-Resource `Aux-SameRes` Baseline: updates `(encoder, dit_base)` + EMA-JEPA aux loss on identical new `fit` data!"""
    b = sample_policy_cfpi_rt(ds, batch_size, rng, device, augment=True, include_cf_bridge=False)
    B = b['act'].shape[0]
    z_slots, z_prec = model.encoder(b['pc0'], b['dg0'], b['dc0'], b['st0'], b['task_id'], b['dt_stride'])
    z_pol = torch.cat([z_slots, z_prec], dim=1)
    eps = torch.randn_like(b['act'])
    tau = torch.rand(B, device=device)
    x_t = (1.0 - tau[:, None, None]) * b['act'] + tau[:, None, None] * eps
    v_pred = model.dit.forward_base(x_t, tau, z_pol, b['dt_stride'])
    loss_fm = _weighted_action_loss(v_pred, b['act'] - eps, b['act'], b['st0'])

    # Auxiliary EMA-JEPA representation regularizer on `slot_enc`
    bw = ds.sample_wm(batch_size // 2, rng, device)
    zw = model.encoder.slot_enc(bw['pc0'], bw['dg0'], bw['dc0'], bw['st0'], bw['task_id'], bw['dt_stride'])
    cr = model.current_fut_repr(zw)
    mz = torch.zeros((zw.shape[0], model.belief_dim), device=device, dtype=zw.dtype)
    so = torch.ones((zw.shape[0], model.belief_dim), device=device, dtype=zw.dtype)
    fj, fp, _, _ = model.world.predict(zw, cr, mz, so, bw['act'], bw['task_id'], bw['dt_stride'])
    ft = model.encode_target_horizons(bw['pc_f'], bw['dg_f'], bw['dc_f'], bw['st_f'], bw['task_id'])
    loss_aux = F.smooth_l1_loss(fj, ft) + 0.4 * F.smooth_l1_loss(fp, model.norm_phys(bw['phys_fut']))
    return loss_fm + 0.25 * loss_aux, {'fm': round(loss_fm.item(), 4), 'aux': round(loss_aux.item(), 4)}


def rt_cfpi_distill_step(model: CFPIJEPARoboTwinPolicy, ds: RoboTwinCFPIDataset,
                         br_pool: BranchRolloutPoolCFPIRT, rng, device, batch_size: int):
    model.eval()
    arm_mask = model.arm_mask.to(device)
    b = sample_policy_cfpi_rt(ds, batch_size, rng, device, augment=True, include_cf_bridge=True)
    B = b['act'].shape[0]
    half = B // 2
    a_mix = torch.cat([b['act_bad'][:half], b['act'][half:]], dim=0)
    tau = 0.12 + 0.44 * torch.rand(B, device=device)
    x_t = (1.0 - tau[:, None, None]) * a_mix + tau[:, None, None] * torch.randn_like(a_mix)
    k_m = (b['dt_stride'] * 4.0).round().long().clamp(2, 4)
    p_m = ((torch.rand(B, device=device) < 0.22) & (b['task_id'] != 3)).long()
    k_m = torch.where(p_m == 1, torch.full_like(k_m, 2), k_m)
    dt_m = 0.25 * k_m.float()

    with torch.no_grad():
        zp, zw, pcs, sts = model._encode_obs((b['pc0'], b['dg0'], b['dc0'], b['st0']), b['task_id'], dt_m, use_wm=True)
        mp_r, sp_r, _, _ = model.belief_filter(pcs, sts)
        use_id = ((p_m == 0) & (torch.rand(B, device=device) < 0.50)).float().view(B, 1)
        mp = use_id * mp_r
        sp = 1.0 - use_id * (1.0 - sp_r)
        ph = use_id * model.belief_filter.phys_probe_mean(mp_r.float()).to(zp.dtype)
        cr = model.current_fut_repr(zw)
        qd = model._extract_qdot_prev(sts)
        c_gate = model._public_contact_gate(pcs, sts)
        cc = model.compute_contact_cue(pcs, sts)
        v_mid = model.dit.forward_vel(
            x_t, torch.full((B,), 0.50, device=device), zp, dt_m, use_cfpi=True,
            mu_psi=mp, sigma_psi=sp, phys_hat=ph, k_mode=k_m, probe_flag=p_m, qdot_prev=qd, contact_cue=cc,
        )
        a0_mid = (x_t + 0.50 * v_mid).clamp(-1.0, 1.0)
        ng = model.world.evaluate_modes_nograd(
            zw, mp, sp, cr, model.belief_filter, a0_mid, b['task_id'], dt_m, k_m, p_m, qd, arm_mask, contact_gate=c_gate
        )
        v_c = model.dit.forward_vel(
            x_t, tau, zp, dt_m, use_cfpi=True,
            mu_psi=mp, sigma_psi=sp, phys_hat=ph, k_mode=k_m, probe_flag=p_m, qdot_prev=qd, contact_cue=cc,
        )
        a0_est = (x_t + tau[:, None, None] * v_c).clamp(-1.0, 1.0)

    gd = model.world.compute_vanishing_guidance(
        zw, mp, sp, cr, model.belief_filter, x_t, v_c, tau, b['task_id'], dt_m, k_m, p_m, qd, arm_mask, contact_gate=c_gate
    )
    with torch.no_grad():
        dv_teach, _, _ = model.dit.apply_vanishing_riemannian(
            x_t, gd['a0'].to(x_t.dtype), gd['g_raw'].to(x_t.dtype), gd['delta_cf'].to(x_t.dtype),
            tau, zp, mp, sp, gd['fb_sum'].to(x_t.dtype), tcd_scale=0.12,
        )
    raw_am = model.dit.amortized(x_t, a0_est, tau, zp, mp, sp, k_m, p_m, qd, ng['fb_sum'].to(x_t.dtype))
    tau_n = ((tau.view(B, 1, 1) - 0.08) / 0.80).clamp(0.0, 1.0)
    dv_stud = torch.sin(math.pi * tau_n) * torch.tanh(ng['delta_cf'].to(x_t.dtype).view(B, 1, 1) / 0.065) * raw_am
    loss = F.smooth_l1_loss(10.0 * dv_stud, 10.0 * dv_teach.detach()) + 0.15 * F.mse_loss(10.0 * dv_stud, 10.0 * dv_teach.detach())
    return loss, {'distill_x100': round(loss.item(), 4), 'dcf': round(float(ng['delta_cf'].float().mean().item()), 4)}


@torch.no_grad()
def eval_rt_cfpi_world(model: CFPIJEPARoboTwinPolicy, val_ds: RoboTwinCFPIDataset, device):
    if len(val_ds.cf_bifurc) == 0:
        return {}
    model.eval()
    rng = np.random.default_rng(777)
    enc = model.wm_encoder if model.wm_frozen else model.encoder.slot_enc
    br_ok, rk_ok, ph_errs, orth_vals = [], [], [], []
    for _ in range(6):
        w1, l2 = val_ds.sample_pairs(val_ds.cf_bifurc, 32, rng, device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            z = enc(w1['pc0'], w1['dg0'], w1['dc0'], w1['st0'], w1['task_id'], w1['dt_stride'])
            mw, sw, _, _ = model.belief_filter(w1['pc0'], w1['st0'])
            cr = model.current_fut_repr(z)
            fw, pw, uw, uiw = model.world.predict(z, cr, mw, sw, w1['act'], w1['task_id'], w1['dt_stride'])
            fl, _, ul, uil = model.world.predict(z, cr, mw, sw, l2['act'], w1['task_id'], l2['dt_stride'])
            ph_errs.append(F.smooth_l1_loss(pw.float(), model.norm_phys(w1['phys_fut'])).item())
            orth_vals.append(orth_covariance_loss(uw, uiw).item())
            t1 = model.encode_target_horizons(w1['pc_f'], w1['dg_f'], w1['dc_f'], w1['st_f'], w1['task_id'])
            t2 = model.encode_target_horizons(l2['pc_f'], l2['dg_f'], l2['dc_f'], l2['st_f'], w1['task_id'])
            d11 = (fw - t1).pow(2).mean((1, 2)); d12 = (fw - t2).pow(2).mean((1, 2))
            d22 = (fl - t2).pow(2).mean((1, 2)); d21 = (fl - t1).pow(2).mean((1, 2))
            br_ok.append(((d11 < d12).float().mean().item() + (d22 < d21).float().mean().item()) * 0.5)
            dqw = model.world.evaluate_decision_quantities(z, mw, sw, fw, cr, uw, uiw, w1['task_id'])
            dql = model.world.evaluate_decision_quantities(z, mw, sw, fl, cr, ul, uil, w1['task_id'])
            rk_ok.append((dqw['q_ens'][..., :3].mean((1, 2)) > dql['q_ens'][..., :3].mean((1, 2))).float().mean().item())
    model.train()
    return {
        'val_cf_branch_acc': round(float(np.mean(br_ok)), 4),
        'val_cf_rank_acc': round(float(np.mean(rk_ok)), 4),
        'val_phys_err': round(float(np.mean(ph_errs)), 4),
        'val_orth_cov': round(float(np.mean(orth_vals)), 5),
    }


@torch.no_grad()
def eval_rt_cfpi_offline(model: CFPIJEPARoboTwinPolicy, val_ds: RoboTwinCFPIDataset, device,
                         mode: str = 'cfpi', distilled: bool = False):
    model.eval()
    rng = np.random.default_rng(12345)
    wp_adp, wp_drift = [], []
    drift_gen = torch.Generator(device=device).manual_seed(202612)
    for _ in range(6):
        b = sample_policy_cfpi_rt(val_ds, 24, rng, device, augment=False, fixed_exec_wp=2)
        obs = (b['pc0'], b['dg0'], b['dc0'], b['st0'])
        gen1 = torch.Generator(device=device).manual_seed(999)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            if mode == 'aux_sameres':
                pa, _ = model.sample_cfpi(obs, b['task_id'], b['dt_stride'], steps=16, mask_jepa=True, generator=gen1)
            elif mode == 'aawr':
                pa, _ = model.sample_cfpi(obs, b['task_id'], b['dt_stride'], steps=16, aawr_only=True, generator=gen1)
            else:
                pa, _ = model.sample_cfpi(obs, b['task_id'], b['dt_stride'], steps=16, adaptive_horizon=True, distilled=distilled, generator=gen1)
        wp_adp.append(F.mse_loss(pa.float()[:, :4], b['act'][:, :4]).item())

        st_d = b['st0'].clone()
        st_d[..., :14] += 0.025 * torch.randn(st_d[..., :14].shape, device=device, generator=drift_gen)
        obs_d = (b['pc0'], b['dg0'], b['dc0'], st_d)
        gend = torch.Generator(device=device).manual_seed(999)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            if mode == 'aux_sameres':
                pda, _ = model.sample_cfpi(obs_d, b['task_id'], b['dt_stride'], steps=16, mask_jepa=True, generator=gend)
            elif mode == 'aawr':
                pda, _ = model.sample_cfpi(obs_d, b['task_id'], b['dt_stride'], steps=16, aawr_only=True, generator=gend)
            else:
                pda, _ = model.sample_cfpi(obs_d, b['task_id'], b['dt_stride'], steps=16, adaptive_horizon=True, distilled=distilled, generator=gend)
        wp_drift.append(F.mse_loss(pda.float()[:, :4], b['act'][:, :4]).item())
    return {'val_wp4_adp': round(float(np.mean(wp_adp)), 5), 'val_wp4_drift': round(float(np.mean(wp_drift)), 5)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('cfpi', 'aawr', 'aux_sameres'), default='cfpi')
    p.add_argument('--base-dino-dir', type=Path,
                   default=Path('data/external_raw/data_rt_v52_dino'))
    p.add_argument('--cd-dir', type=Path,
                   default=Path('data/external_raw/data_rt_cdjepa'))
    p.add_argument('--v54-dir', type=Path,
                   default=Path('data/external_raw/data_rt_v54_aug'))
    p.add_argument('--cfpi-dir', type=Path,
                   default=Path('data'))
    p.add_argument('--branches-pt', type=Path,
                   default=Path('data/fit_rt_cfpi_branches.pt'))
    p.add_argument('--aux-ckpt', type=Path,
                   default=Path('models/robotwin/aux_base_trunk.pt'))
    p.add_argument('--resume-world-ckpt', type=Path, default=None,
                   help='Optional Stage-1 CFPI checkpoint to reuse pre-trained world model & belief filter')
    p.add_argument('--resume-rec-ckpt', type=Path, default=None,
                   help='Optional CFPI checkpoint containing already-trained Stage-2B rec_branch weights')
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pretrain-steps', type=int, default=4500)
    p.add_argument('--policy-steps', type=int, default=7000)
    p.add_argument('--distill-steps', type=int, default=2200)
    p.add_argument('--batch-size', type=int, default=48)
    p.add_argument('--lr', type=float, default=2.5e-4)
    p.add_argument('--seed', type=int, default=2026)
    a = p.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda')
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    fit_tr, fit_eq, fit_bif, fit_src = load_rt_cfpi_split(a.base_dino_dir, a.cd_dir, a.v54_dir, a.cfpi_dir, 'fit', a.phase4_root)
    val_tr, val_eq, val_bif, val_src = load_rt_cfpi_split(a.base_dino_dir, a.cd_dir, None, None, 'development', a.phase4_root)
    fit_ds = RoboTwinCFPIDataset(fit_tr, fit_eq, fit_bif, fit_src)
    val_ds = RoboTwinCFPIDataset(val_tr, val_eq, val_bif, val_src)

    st_cat = np.concatenate([t.state for t in fit_tr if not t.is_corrupt_rand], axis=0)
    ph_cat = np.concatenate([t.phys for t in fit_tr if not t.is_corrupt_rand], axis=0)
    st_m, st_s = st_cat.mean(0).astype(np.float32), np.maximum(st_cat.std(0), 1e-2).astype(np.float32)
    ph_m, ph_s = ph_cat.mean(0).astype(np.float32), np.maximum(ph_cat.std(0), 1e-2).astype(np.float32)

    model = CFPIJEPARoboTwinPolicy(
        state_dim=STATE_DIM_V52, action_dim=14, dim=384, num_slots=10,
        patches_per_view=32, horizon=HORIZON_V52, num_horizons=4, dec_dim=32,
        phys_dim=PHYS_DIM_V52, depth=6, num_tasks=8,
    ).to(device)
    model.set_norm_stats(st_m, st_s, ph_m, ph_s)
    aux_ck = torch.load(a.aux_ckpt, map_location=device, weights_only=False)
    rng = np.random.default_rng(a.seed)
    history = []

    if a.mode == 'aux_sameres':
        model.freeze_world_and_load_base_policy(aux_ck['weights'])
        model.target_encoder.load_state_dict(model.encoder.slot_enc.state_dict())
        for p_m in list(model.encoder.parameters()) + list(model.world.parameters()) + list(model.slot_to_fut.parameters()):
            p_m.requires_grad_(True)
        for n, p_d in model.dit.named_parameters():
            if not n.startswith(('cfpi_adapter.', 'tau_riem.', 'riem_', 'amortized.')):
                p_d.requires_grad_(True)
        params = [p_x for p_x in model.parameters() if p_x.requires_grad]
        opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=1e-4)
        sch = _make_warmup_cosine(opt, a.policy_steps, warmup_steps=300)
        ema_m = copy.deepcopy(model).eval()
        for p_e in ema_m.parameters():
            p_e.requires_grad_(False)
        best_sc = 1e9
        for step in range(1, a.policy_steps + 1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss, pd = rt_aux_sameres_step(model, fit_ds, rng, device, a.batch_size)
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 2.0); opt.step(); sch.step()
            model.update_ema(0.995)
            update_ema_weights(ema_m, model, decay=min(0.995, (1.0 + step) / (10.0 + step)))
            if step % 1000 == 0 or step == a.policy_steps:
                vm = eval_rt_cfpi_offline(ema_m, val_ds, device, mode='aux_sameres')
                history.append(dict(mode='aux_sameres', step=step, **pd, **vm))
                print(f"[RT-AUX-SAMERES] {step}/{a.policy_steps} {pd} {vm} ({time.time()-t0:.0f}s)", flush=True)
                sc = 0.5 * vm['val_wp4_adp'] + 0.5 * vm['val_wp4_drift']
                if sc <= best_sc:
                    best_sc = sc
                    torch.save(dict(
                        version='rt_cfpi_aux_sameres', state_dim=STATE_DIM_V52, action_dim=14,
                        dim=384, depth=6, num_slots=10, patches_per_view=32, horizon=HORIZON_V52,
                        num_horizons=4, dec_dim=32, phys_dim=PHYS_DIM_V52, num_tasks=8,
                        weights=ema_m.state_dict(), val=vm,
                    ), a.out / 'aux_sameres_best.pt')
        (a.out / 'aux_sameres_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        return

    if a.mode == 'aawr':
        model.freeze_world_and_load_base_policy(aux_ck['weights'])
        critic = PrivilegedAdvantageCriticRT(dim=384, phys_dim=PHYS_DIM_V52, action_dim=14, horizon=HORIZON_V52).to(device)
        opt_base, pol_p = _configure_stage2_trainable_rt(model, a.lr)
        # Use identical trainable policy parameter set + critic for strict apple-to-apple fairness!
        for p_c in critic.parameters():
            p_c.requires_grad_(True)
        opt_base.add_param_group({'params': list(critic.parameters()), 'lr': a.lr})
        params = pol_p + list(critic.parameters())
        opt = opt_base
        sch = _make_warmup_cosine(opt, a.policy_steps, warmup_steps=350)
        ema_m = copy.deepcopy(model).eval()
        for p_e in ema_m.parameters():
            p_e.requires_grad_(False)
        best_sc = 1e9
        for step in range(1, a.policy_steps + 1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss, pd = rt_aawr_step(model, critic, fit_ds, rng, device, a.batch_size)
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 2.0); opt.step(); sch.step()
            update_ema_weights(ema_m, model, decay=min(0.995, (1.0 + step) / (10.0 + step)))
            if step % 1000 == 0 or step == a.policy_steps:
                vm = eval_rt_cfpi_offline(ema_m, val_ds, device, mode='aawr')
                history.append(dict(mode='aawr', step=step, **pd, **vm))
                print(f"[RT-AAWR] {step}/{a.policy_steps} {pd} {vm} ({time.time()-t0:.0f}s)", flush=True)
                sc = 0.5 * vm['val_wp4_adp'] + 0.5 * vm['val_wp4_drift']
                if sc <= best_sc:
                    best_sc = sc
                    torch.save(dict(
                        version='rt_cfpi_aawr', state_dim=STATE_DIM_V52, action_dim=14,
                        dim=384, depth=6, num_slots=10, patches_per_view=32, horizon=HORIZON_V52,
                        num_horizons=4, dec_dim=32, phys_dim=PHYS_DIM_V52, num_tasks=8,
                        weights=ema_m.state_dict(), val=vm,
                    ), a.out / 'aawr_best.pt')
        (a.out / 'aawr_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        return

    # --- Full `CFPI-JEPA` + `CFPI-Distill` ---
    br_pool = BranchRolloutPoolCFPIRT(a.branches_pt)
    if a.resume_world_ckpt is not None and a.resume_world_ckpt.exists():
        print(f"[RT-CFPI] Resuming pre-trained Stage-1 world model from {a.resume_world_ckpt}...", flush=True)
        w_ck = torch.load(a.resume_world_ckpt, map_location=device, weights_only=False)['weights']
        cur_sd = model.state_dict()
        wm_prefixes = ('wm_encoder.', 'target_encoder.', 'target_proj.', 'world.', 'belief_filter.', 'slot_to_fut.', 'cur_phys_head.', 'phys_mean', 'phys_std')
        for k, v in w_ck.items():
            if k.startswith(wm_prefixes) and k in cur_sd and cur_sd[k].shape == v.shape:
                cur_sd[k] = v.clone()
        model.load_state_dict(cur_sd, strict=True)
        model.encoder.slot_enc.load_state_dict(model.wm_encoder.state_dict(), strict=True)
    else:
        slot_init = {k[len('encoder.slot_enc.'):]: v.clone() for k, v in aux_ck['weights'].items() if k.startswith('encoder.slot_enc.')}
        model.encoder.slot_enc.load_state_dict(slot_init, strict=True)
        model.target_encoder.load_state_dict(slot_init, strict=True)

        wm_params = [
            p_x for n, p_x in model.named_parameters()
            if p_x.requires_grad and not n.startswith(('dit.', 'bcp_head.', 'rec_branch.', 'encoder.dense_pt_mlp.', 'encoder.prec_'))
        ]
        opt1 = torch.optim.AdamW(wm_params, lr=a.lr, weight_decay=1e-4)
        sch1 = _make_warmup_cosine(opt1, a.pretrain_steps, warmup_steps=300)
        best_s1_sc, best_s1_sd = 1e9, None
        for step in range(1, a.pretrain_steps + 1):
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss, ld = rt_cfpi_stage1_step(model, fit_ds, br_pool, rng, device, a.batch_size)
            loss.backward(); torch.nn.utils.clip_grad_norm_(wm_params, 2.0); opt1.step(); sch1.step()
            model.update_ema(decay=0.994)
            if step % 500 == 0 or step == a.pretrain_steps:
                wm_m = eval_rt_cfpi_world(model, val_ds, device)
                print(f"[RT-CFPI] stage1 {step}/{a.pretrain_steps} loss={loss.item():.4f} {ld} {wm_m} ({time.time()-t0:.0f}s)", flush=True)
                if wm_m and step >= 500:
                    s1_sc = 0.5 * wm_m['val_phys_err'] + 0.08 * (1.0 - wm_m['val_cf_branch_acc']) + 0.08 * (1.0 - wm_m['val_cf_rank_acc'])
                    if s1_sc < best_s1_sc:
                        best_s1_sc = s1_sc
                        best_s1_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_s1_sd is not None:
            model.load_state_dict(best_s1_sd)

    model.freeze_world_and_load_base_policy(aux_ck['weights'])
    calibrate_rt_cfpi_heads(model, fit_ds, br_pool, device, steps=1100)
    wm_metrics = eval_rt_cfpi_world(model, val_ds, device)
    print(f"[RT-CFPI] CALIBRATED WORLD + CLEAN TRUNK READY: {wm_metrics}", flush=True)

    preloaded_rec_sd = None
    if a.resume_rec_ckpt is not None and a.resume_rec_ckpt.exists():
        r_ck = torch.load(a.resume_rec_ckpt, map_location='cpu', weights_only=False).get('weights', {})
        if bool(r_ck.get('rec_flow_ready', torch.tensor(False)).item()):
            rb_sd = {k[len('rec_branch.'):]: v.clone() for k, v in r_ck.items() if k.startswith('rec_branch.')}
            if rb_sd:
                preloaded_rec_sd = rb_sd
                print(f"[RT-CFPI] Preloaded trained Stage-2B rec_branch ({len(rb_sd)} tensors) from {a.resume_rec_ckpt}", flush=True)

    ref_dit = copy.deepcopy(model.dit).eval()
    for p_r in ref_dit.parameters():
        p_r.requires_grad_(False)

    opt2, s2_p = _configure_stage2_trainable_rt(model, a.lr)
    sch2 = _make_warmup_cosine(opt2, a.policy_steps, warmup_steps=350)
    ema_m = copy.deepcopy(model).eval()
    for p_e in ema_m.parameters():
        p_e.requires_grad_(False)

    best_sc = 1e9
    for step in range(1, a.policy_steps + 1):
        opt2.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            loss, pd = rt_cfpi_stage2_step(model, ref_dit, fit_ds, br_pool, rng, device, a.batch_size)
        loss.backward(); torch.nn.utils.clip_grad_norm_(s2_p, 2.0); opt2.step(); sch2.step()
        update_ema_weights(ema_m, model, decay=min(0.995, (1.0 + step) / (10.0 + step)))
        if step % 1000 == 0 or step == a.policy_steps:
            vm = eval_rt_cfpi_offline(ema_m, val_ds, device, mode='cfpi')
            vm.update(wm_metrics)
            history.append(dict(stage=2, step=step, elapsed_s=round(time.time() - t0, 1), **pd, **vm))
            print(f"[RT-CFPI] stage2A {step}/{a.policy_steps} {pd} {vm} ({time.time()-t0:.0f}s)", flush=True)
            sc = 0.5 * vm['val_wp4_adp'] + 0.5 * vm['val_wp4_drift']
            if sc <= best_sc:
                best_sc = sc
                torch.save(dict(
                    version='rt_cfpi_jepa_v1', state_dim=STATE_DIM_V52, action_dim=14,
                    dim=384, depth=6, num_slots=10, patches_per_view=32, horizon=HORIZON_V52,
                    num_horizons=4, dec_dim=32, phys_dim=PHYS_DIM_V52, num_tasks=8,
                    weights=ema_m.state_dict(), val=vm,
                ), a.out / 'cfpi_jepa_best.pt')
    model.load_state_dict(torch.load(a.out / 'cfpi_jepa_best.pt', map_location=device, weights_only=False)['weights'])

    # Stage-2B: Train or reuse Clock-Deconfounded Counterfactual Drop-Recovery Flow (`rec_branch`) on pure `priv_phys_rec` pool!
    if preloaded_rec_sd is not None:
        model.rec_branch.load_state_dict({k: v.to(device) for k, v in preloaded_rec_sd.items()}, strict=True)
        for p_r in model.rec_branch.parameters():
            p_r.requires_grad_(False)
        model.rec_branch.eval()
        model.rec_flow_ready.fill_(True)
        print("[RT-CFPI] Attached preloaded Stage-2B rec_branch -> rec_flow_ready=True!", flush=True)
    else:
        train_clockfree_recovery_flow_rt(
            model, aux_ck['weights'], fit_ds, rng, device, use_amp=use_amp, steps=3600, batch_size=a.batch_size, lr=1.5e-4,
        )
    vm_s2b = eval_rt_cfpi_offline(model, val_ds, device, mode='cfpi')
    vm_s2b.update(wm_metrics)
    torch.save(dict(
        version='rt_cfpi_jepa_v1', state_dim=STATE_DIM_V52, action_dim=14,
        dim=384, depth=6, num_slots=10, patches_per_view=32, horizon=HORIZON_V52,
        num_horizons=4, dec_dim=32, phys_dim=PHYS_DIM_V52, num_tasks=8,
        weights=model.state_dict(), val=vm_s2b,
    ), a.out / 'cfpi_jepa_best.pt')
    print(f"[RT-CFPI] Saved full CFPI-JEPA (Stage-2A + Stage-2B rec_flow) -> {a.out / 'cfpi_jepa_best.pt'} ({vm_s2b})", flush=True)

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
                loss_d, dd = rt_cfpi_distill_step(model, fit_ds, br_pool, rng, device, a.batch_size)
            loss_d.backward(); torch.nn.utils.clip_grad_norm_(am_p, 2.0); opt_d.step()
            if step % 500 == 0 or step == a.distill_steps:
                print(f"[RT-CFPI] distill {step}/{a.distill_steps} {dd} ({time.time()-t0:.0f}s)", flush=True)
        vm_fin = eval_rt_cfpi_offline(model, val_ds, device, mode='cfpi', distilled=True)
        vm_fin.update(wm_metrics)
        history.append(dict(stage='distill_eval', step=a.distill_steps, **vm_fin))
        torch.save(dict(
            version='rt_cfpi_jepa_v1', distilled=True, state_dim=STATE_DIM_V52, action_dim=14,
            dim=384, depth=6, num_slots=10, patches_per_view=32, horizon=HORIZON_V52,
            num_horizons=4, dec_dim=32, phys_dim=PHYS_DIM_V52, num_tasks=8,
            weights=model.state_dict(), val=vm_fin,
        ), a.out / 'cfpi_distill_best.pt')
        print(f"[RT-CFPI] Saved distilled -> {a.out / 'cfpi_distill_best.pt'} ({vm_fin})", flush=True)

    (a.out / 'cfpi_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
