"""Unified 2-Task ManiSkill3 Trainer (`StackCube` + `PickCube`) for `CD-JEPA` & Matched Baselines.

Uses the EXACT SAME `PhysicalBeliefFilter` + 4-Objective `CDWorldDecisionModel` + Two-Phase `CFBridgeDiT`
as RoboTwin 2.0 (`cd_jepa.py`), trained jointly on `StackCube` (task_id=0) and `PickCube` (task_id=1)
using `robot_phase4` (`fit` split) + `data_stack_rft_v2` (80 fit seeds) + `data_pick_rft_v2` (80 fit seeds).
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
import torch.nn.functional as F

from cd_jepa import CDJEPAManiSkillPolicy
from dataset_ms import HIST_LEN, load_phase4_ms, load_rft_dir
from oc_cjad_v5 import vicreg_loss
from train_oc_cjad_v2 import compute_norm_stats

HORIZON_MS_CD = 12


@torch.no_grad()
def update_ema(ema_model, src_model, decay: float = 0.995):
    for p_e, p_s in zip(ema_model.parameters(), src_model.parameters()):
        p_e.data.mul_(decay).add_(p_s.data, alpha=1.0 - decay)


class ManiSkillCDDataset:
    """Balanced 2-Task (`StackCube` + `PickCube`) Dataset with Equivalence/Bifurcation Pairs & CF-Bridge."""

    def __init__(self, trajs: list, cf_groups: dict):
        self.trajs = trajs
        self.policy_by_task = {0: [], 1: []}
        self.wm_all = []
        self.cf_equiv = []
        self.cf_bifurc = []
        self.fail_by_source = {}
        self.equiv_by_source = {}

        for sk, idxs in cf_groups.items():
            wins = [i for i in idxs if trajs[i].end_success > 0.5]
            fails = [i for i in idxs if trajs[i].end_success < 0.5]
            if fails:
                self.fail_by_source[sk] = fails
            if len(wins) >= 2:
                self.equiv_by_source[sk] = wins
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    ia, ib = idxs[a_i], idxs[b_i]
                    ta, tb = trajs[ia], trajs[ib]
                    if np.max(np.abs(ta.actions[:4] - tb.actions[:4])) < 1.5e-2:
                        continue
                    if ta.end_success > 0.5 and tb.end_success > 0.5:
                        self.cf_equiv.append((ia, ib))
                    elif ta.end_success != tb.end_success:
                        self.cf_bifurc.append((ia, ib) if ta.end_success > tb.end_success else (ib, ia))

        for idx, tr in enumerate(trajs):
            for t in range(max(tr.T - 2, 1)):
                self.wm_all.append((idx, t))
            if tr.end_success > 0.5 and tr.task_id in self.policy_by_task:
                reps = 2 if tr.is_rft else 1
                for t in range(max(tr.T - 1, 1)):
                    if tr.expert[t]:
                        for _ in range(reps):
                            self.policy_by_task[tr.task_id].append((idx, t))

        self.policy_by_task = {k: np.asarray(v, np.int32) for k, v in self.policy_by_task.items() if len(v) > 0}
        self.wm_all = np.asarray(self.wm_all, np.int32)
        self.cf_equiv = np.asarray(self.cf_equiv, np.int32) if self.cf_equiv else np.zeros((0, 2), np.int32)
        self.cf_bifurc = np.asarray(self.cf_bifurc, np.int32) if self.cf_bifurc else np.zeros((0, 2), np.int32)

    def _synth_bad_ms(self, act_w: np.ndarray, rng) -> np.ndarray:
        bad = act_w.copy()
        m = int(rng.integers(0, 3))
        if m == 0:
            bad[:6, 3] = 1.0  # Premature gripper release
            bad[:, :3] += rng.normal(0.0, 0.22, size=(1, 3)).astype(np.float32)
        elif m == 1:
            bad[:, 3] = -bad[:, 3]  # Inverted gripper command
            bad[:, :3] += rng.normal(0.0, 0.18, size=(1, 3)).astype(np.float32)
        else:
            bad[:, :3] += rng.uniform(-0.45, 0.45, size=(1, 3)).astype(np.float32)
        return np.clip(bad, -1.0, 1.0)

    def collate(self, items, device, rng=None, augment=False, keep_clean=False,
                include_futures=True, include_cf_bridge=False, fixed_exec=None):
        B = len(items)
        pc0 = np.empty((B, HIST_LEN, 512, 6), np.float32)
        st0 = np.empty((B, HIST_LEN, 32), np.float32)
        act = np.empty((B, HORIZON_MS_CD, 4), np.float32)
        act_bad = np.empty((B, HORIZON_MS_CD, 4), np.float32) if include_cf_bridge else None
        act_eq = np.empty((B, HORIZON_MS_CD, 4), np.float32) if include_cf_bridge else None
        has_eq = np.zeros((B,), np.float32) if include_cf_bridge else None
        phys_cur = np.empty((B, 12), np.float32)
        phys_fut = np.empty((B, 4, 12), np.float32)
        commit_y = np.empty((B, 4), np.float32)
        labels = np.empty((B, 3), np.float32)
        task_id = np.empty((B,), np.int64)
        dt_stride = np.empty((B,), np.float32)

        if include_futures:
            pc_fs = [np.empty((B, HIST_LEN, 512, 6), np.float32) for _ in range(4)]
            st_fs = [np.empty((B, HIST_LEN, 32), np.float32) for _ in range(4)]

        h_steps = (2, 4, 8, 12)
        exec_menu = (2, 2, 2, 3, 4, 4)
        for i, (idx, t) in enumerate(items):
            tr = self.trajs[idx]
            pc0[i], st0[i] = tr.window(t)
            a_idx = np.minimum(np.arange(t, t + HORIZON_MS_CD), tr.T - 1)
            act[i] = tr.actions[a_idx]
            ewp = int(fixed_exec) if fixed_exec is not None else int(exec_menu[rng.integers(0, len(exec_menu))] if rng is not None else 2)
            dt_stride[i] = 0.25 * float(ewp)

            i0 = min(max(t - 1, 0), tr.T - 1)
            phys_cur[i] = tr.phys[i0]
            for hi, hs in enumerate(h_steps):
                ih = min(t + hs - 1, tr.T - 1)
                phys_fut[i, hi] = tr.phys[ih]
                if include_futures:
                    pc_fs[hi][i], st_fs[hi][i] = tr.window(min(t + hs, tr.T))

            # Non-Monotonic Chatter-Free Commitment Target for k in {2, 3, 4} (indices 1, 2, 3)
            # Pre-grasp, gripper transition, AND pre-placement/stacking alignment favor k=2;
            # Free-space transport and steady terminal hold favor k=4!
            d_tcp_obj = float(np.linalg.norm(phys_cur[i, 7:10]))
            d_obj_goal = float(np.linalg.norm(phys_cur[i, 4:7]))
            near_grasp = (d_tcp_obj < 0.055) and (tr.grasp[i0] < 0.5)
            is_steady_hold = (d_obj_goal < 0.025) and (float(np.max(np.abs(act[i, :4, :3]))) < 0.14)
            near_place = (tr.task_id == 0) and (tr.grasp[i0] > 0.5) and (d_obj_goal < 0.085) and (not is_steady_hold)
            g0 = act[i, 0, 3]
            g_sw = float(np.max(np.abs(act[i, :4, 3] - g0))) > 0.45
            if tr.end_success > 0.5:
                if g_sw or near_grasp or near_place:
                    commit_y[i] = (0.90, 0.96, 0.80, 0.56)
                else:
                    commit_y[i] = (0.80, 0.84, 0.92, 0.98)
            else:
                commit_y[i] = (0.18, 0.14, 0.06, 0.02)

            i8 = min(t + 7, tr.T - 1)
            labels[i] = (tr.end_success, tr.grasp[i8], float(np.clip(tr.progress[i8] * 4.0, -1.0, 2.0)))
            task_id[i] = tr.task_id

            if include_cf_bridge and rng is not None:
                fc = self.fail_by_source.get(tr.source_key)
                if fc and t < 4 and rng.random() < 0.55:
                    ftr = self.trajs[int(fc[rng.integers(0, len(fc))])]
                    f_idx = np.minimum(np.arange(min(t, ftr.T - 1), min(t, ftr.T - 1) + HORIZON_MS_CD), ftr.T - 1)
                    cb = ftr.actions[f_idx]
                    act_bad[i] = cb if np.max(np.abs(cb[:4] - act[i, :4])) > 0.05 else self._synth_bad_ms(act[i], rng)
                else:
                    act_bad[i] = self._synth_bad_ms(act[i], rng)

                ec = [x for x in self.equiv_by_source.get(tr.source_key, ()) if x != idx]
                if ec and t < 4:
                    etr = self.trajs[int(ec[rng.integers(0, len(ec))])]
                    e_idx = np.minimum(np.arange(min(t, etr.T - 1), min(t, etr.T - 1) + HORIZON_MS_CD), etr.T - 1)
                    act_eq[i] = etr.actions[e_idx]
                    has_eq[i] = 1.0
                else:
                    act_eq[i] = act[i]

        out = {
            'pc0': torch.from_numpy(pc0).to(device, non_blocking=True),
            'st0': torch.from_numpy(st0).to(device, non_blocking=True),
            'act': torch.from_numpy(act).to(device, non_blocking=True),
            'phys_cur': torch.from_numpy(phys_cur).to(device, non_blocking=True),
            'phys_fut': torch.from_numpy(phys_fut).to(device, non_blocking=True),
            'commit_y': torch.from_numpy(commit_y).to(device, non_blocking=True),
            'labels': torch.from_numpy(labels).to(device, non_blocking=True),
            'task_id': torch.from_numpy(task_id).to(device, non_blocking=True),
            'dt_stride': torch.from_numpy(dt_stride).to(device, non_blocking=True),
        }
        if keep_clean:
            out['pc0_clean'] = out['pc0'].clone()
            out['st0_clean'] = out['st0'].clone()
        if include_futures:
            out['pc_f'] = [torch.from_numpy(x).to(device, non_blocking=True) for x in pc_fs]
            out['st_f'] = [torch.from_numpy(x).to(device, non_blocking=True) for x in st_fs]
        if include_cf_bridge:
            out['act_bad'] = torch.from_numpy(act_bad).to(device, non_blocking=True)
            out['act_equiv'] = torch.from_numpy(act_eq).to(device, non_blocking=True)
            out['has_equiv'] = torch.from_numpy(has_eq).to(device, non_blocking=True)
        if augment:
            out['pc0'][..., :3] += torch.randn_like(out['pc0'][..., :3]) * 0.002
            out['pc0'][..., 3:6] = (out['pc0'][..., 3:6] + torch.randn_like(out['pc0'][..., 3:6]) * 0.03).clamp(0.0, 1.0)
        return out

    def sample_wm(self, batch_size, rng, device):
        items = self.wm_all[rng.integers(0, len(self.wm_all), size=batch_size)]
        return self.collate(items, device, rng=rng, augment=True, keep_clean=True, include_futures=True)

    def sample_pairs(self, pool, batch_size, rng, device):
        pairs = pool[rng.integers(0, len(pool), size=batch_size)]
        b1 = self.collate([(int(a), 0) for a, _ in pairs], device, rng=rng, augment=True, include_futures=True, fixed_exec=2)
        b2 = self.collate([(int(b), 0) for _, b in pairs], device, rng=rng, augment=False, include_futures=True, fixed_exec=2)
        b2['pc0'] = b1['pc0'].clone(); b2['st0'] = b1['st0'].clone()
        return b1, b2

    def sample_policy(self, batch_size, rng, device, augment=True, include_cf_bridge=False, fixed_exec=None):
        tasks = list(self.policy_by_task.keys())
        items = []
        per_t = batch_size // len(tasks)
        for idx_t, tid in enumerate(tasks):
            k = (batch_size - len(items)) if idx_t == len(tasks) - 1 else per_t
            pool = self.policy_by_task[tid]
            items.extend(pool[rng.integers(0, len(pool), size=k)].tolist())
        b = self.collate(items, device, rng=rng, augment=augment, include_futures=False,
                         include_cf_bridge=include_cf_bridge, fixed_exec=fixed_exec)
        if augment:
            b['st0'][..., :9] += torch.randn_like(b['st0'][..., :9]) * 0.008
            b['st0'][..., 9:18] += torch.randn_like(b['st0'][..., 9:18]) * 0.03
        return b


def _ms_loss(pred: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
    H, D = pred.shape[1], pred.shape[2]
    w_h = torch.linspace(1.6, 0.5, H, device=pred.device, dtype=pred.dtype).view(1, H, 1)
    w_d = torch.ones((1, 1, D), device=pred.device, dtype=pred.dtype)
    w_d[:, :, 3] = 2.0
    return ((pred - targ).pow(2) * w_h * w_d).mean()


def ms_cd_stage1_step(model: CDJEPAManiSkillPolicy, ds: ManiSkillCDDataset, rng, device, batch_size, mode):
    b = ds.sample_wm(batch_size, rng, device)
    z_wm = model.encoder(b['pc0'], b['st0'], b['task_id'])
    mu_psi, sigma_psi, prec_t, carry_0 = model.belief_filter(b['pc0'], b['st0'])
    f_jepa, f_phys, u_dec = model.world.predict(z_wm, mu_psi, sigma_psi, b['act'], b['task_id'], b['dt_stride'])
    p_cur = model.norm_phys(b['phys_cur'])
    p_fut = model.norm_phys(b['phys_fut'])

    if mode == 'aux':
        f_targ = model.encode_target_horizons(b['pc_f'], b['st_f'], b['task_id'])
        with torch.no_grad():
            z_clean = model.target_encoder(b['pc0_clean'], b['st0_clean'], b['task_id'])
        l_inv = (1.0 - F.cosine_similarity(z_wm, z_clean, dim=-1)).mean()
        l_p = F.smooth_l1_loss(f_jepa, f_targ) + 0.5 * F.smooth_l1_loss(f_phys, p_fut) + \
              0.5 * F.smooth_l1_loss(model.cur_phys_head(z_wm.mean(1)), p_cur)
        return l_p + 0.3 * l_inv + 0.05 * vicreg_loss(z_wm), dict(jepa=round(l_p.item(), 4))

    if mode == 'cd_jepa':
        f_targ = model.encode_target_horizons(b['pc_f'], b['st_f'], b['task_id'])
        with torch.no_grad():
            z_clean = model.target_encoder(b['pc0_clean'], b['st0_clean'], b['task_id'])
        l_inv = (1.0 - F.cosine_similarity(z_wm, z_clean, dim=-1)).mean()
        # 2-step Bayesian belief + online latent innovation supervision
        S = model.num_slots
        f_h0_true = f_targ[:, :S].detach()
        f_h0_pred = f_jepa[:, :S].detach()
        mu_1, sig_1, _, _ = model.belief_filter(
            b['pc_f'][0], b['st_f'][0], belief_carry=carry_0, f_cur=f_h0_true, f_pred_prev=f_h0_pred
        )
        u_targ = model.world.extract_u_dec(f_targ, mu_psi.detach(), sigma_psi.detach(), b['task_id']).detach()
        u_post = model.world.extract_u_dec(f_jepa.detach(), mu_1, sig_1, b['task_id'])
        cur_r = model.current_fut_repr(z_wm)
        l_dyn = (1.5 * F.smooth_l1_loss(f_jepa, f_targ) + 0.7 * F.smooth_l1_loss(u_dec, u_targ)
                 + 0.35 * F.smooth_l1_loss(u_post, u_targ)
                 + 0.6 * F.smooth_l1_loss(f_phys, p_fut) + 0.5 * F.smooth_l1_loss(model.cur_phys_head(z_wm.mean(1)), p_cur)
                 + 0.30 * l_inv + 0.05 * vicreg_loss(z_wm))
        realized, targ_r = f_jepa, f_targ
    else:
        cur_r = model.current_fut_repr(z_wm)
        mu_1, sig_1, _, _ = model.belief_filter(b['pc_f'][0], b['st_f'][0], belief_carry=carry_0)
        u_targ = model.world.extract_u_dec(p_fut, mu_psi.detach(), sigma_psi.detach(), b['task_id']).detach()
        u_post = model.world.extract_u_dec(f_phys.detach(), mu_1, sig_1, b['task_id'])
        l_dyn = (1.8 * F.smooth_l1_loss(f_phys, p_fut) + 0.7 * F.smooth_l1_loss(u_dec, u_targ)
                 + 0.35 * F.smooth_l1_loss(u_post, u_targ) + 0.6 * F.smooth_l1_loss(cur_r.squeeze(1), p_cur))
        realized, targ_r = f_phys, p_fut

    l_dec = torch.tensor(0.0, device=device)
    win_m = b['labels'][:, 0] > 0.5
    if win_m.any():
        u_star, v_logit = model.world.optimal_anchor(z_wm.detach(), mu_psi.detach(), sigma_psi.detach(), b['task_id'], b['dt_stride'])
        l_dec = l_dec + F.smooth_l1_loss(u_star[win_m], u_targ[win_m]) + \
                0.5 * F.binary_cross_entropy_with_logits(v_logit, b['labels'][:, 0])

    cf_bs = max(batch_size // 2, 16)
    if len(ds.cf_equiv) >= 8:
        e1, e2 = ds.sample_pairs(ds.cf_equiv, cf_bs // 2, rng, device)
        ze = model.encoder(e1['pc0'], e1['st0'], e1['task_id'])
        me, se, _, _ = model.belief_filter(e1['pc0'], e1['st0'])
        _, _, ue1 = model.world.predict(ze, me, se, e1['act'], e1['task_id'], e1['dt_stride'])
        _, _, ue2 = model.world.predict(ze, me, se, e2['act'], e2['task_id'], e2['dt_stride'])
        l_dec = l_dec + 0.8 * F.smooth_l1_loss(ue1, ue2)

    l_rank = torch.tensor(0.0, device=device)
    if len(ds.cf_bifurc) >= 8:
        w1, l2 = ds.sample_pairs(ds.cf_bifurc, cf_bs, rng, device)
        zw = model.encoder(w1['pc0'], w1['st0'], w1['task_id'])
        mw, sw_b, _, _ = model.belief_filter(w1['pc0'], w1['st0'])
        cur_w = model.current_fut_repr(zw).detach()
        fw, pw, uw = model.world.predict(zw, mw, sw_b, w1['act'], w1['task_id'], w1['dt_stride'])
        fl, pl, ul = model.world.predict(zw, mw, sw_b, l2['act'], l2['task_id'], l2['dt_stride'])
        if mode == 'cd_jepa':
            tw = model.encode_target_horizons(w1['pc_f'], w1['st_f'], w1['task_id'])
            tl = model.encode_target_horizons(l2['pc_f'], l2['st_f'], l2['task_id'])
            l_dec = l_dec + F.smooth_l1_loss(fw - fl, tw - tl)
            rw_r, rl_r = fw, fl
        else:
            l_dec = l_dec + F.smooth_l1_loss(pw - pl, model.norm_phys(w1['phys_fut']) - model.norm_phys(l2['phys_fut']))
            rw_r, rl_r = pw, pl
        u_dist = (uw - ul).norm(dim=-1).mean(dim=-1)
        u_st_cf, _ = model.world.optimal_anchor(zw.detach(), mw.detach(), sw_b.detach(), w1['task_id'], w1['dt_stride'])
        d_pos = (1.0 - F.cosine_similarity(u_st_cf, uw.detach(), dim=-1)).mean(dim=-1)
        d_neg = (1.0 - F.cosine_similarity(u_st_cf, ul.detach(), dim=-1)).mean(dim=-1)
        l_dec = l_dec + 0.7 * F.relu(1.10 - u_dist).mean() + 0.6 * F.relu(0.22 + d_pos - d_neg).mean()

        qw, _ = model.world.evaluate_q_and_info(zw.detach(), mw.detach(), sw_b.detach(), rw_r, cur_w, uw)
        ql, _ = model.world.evaluate_q_and_info(zw.detach(), mw.detach(), sw_b.detach(), rl_r, cur_w, ul)
        l_rank = F.softplus(1.0 - 3.2 * (qw[..., :4].mean(dim=(1, 2)) - ql[..., :4].mean(dim=(1, 2)))).mean()

    q_pred, dprec_hat = model.world.evaluate_q_and_info(
        z_wm.detach(), mu_psi.detach(), sigma_psi.detach(), realized.detach(), cur_r.detach(), u_dec.detach()
    )
    q_real, _ = model.world.evaluate_q_and_info(
        z_wm.detach(), mu_psi.detach(), sigma_psi.detach(), targ_r.detach(), cur_r.detach(), u_targ.detach()
    )
    yc_exp = b['commit_y'].unsqueeze(1).expand(-1, q_pred.shape[1], -1)
    l_commit = 0.65 * F.binary_cross_entropy_with_logits(q_pred[..., :4], yc_exp) + \
               0.35 * F.binary_cross_entropy_with_logits(q_real[..., :4], yc_exp) + l_rank

    with torch.no_grad():
        fut_dp = []
        for hi in range(4):
            _, _, pfh, _ = model.belief_filter(b['pc_f'][hi], b['st_f'][hi])
            fut_dp.append((pfh - prec_t).clamp(0.0, 4.0))
        targ_dp = torch.stack(fut_dp, dim=1)
    l_info = F.smooth_l1_loss(dprec_hat, targ_dp)
    total = l_dyn + 1.1 * l_dec + 1.0 * l_commit + 0.5 * l_info
    return total, dict(dyn=round(l_dyn.item(), 4), dec=round(l_dec.item(), 4), com=round(l_commit.item(), 4))


def ms_cd_stage2_step(model: CDJEPAManiSkillPolicy, ds: ManiSkillCDDataset, rng, device, batch_size, mode,
                      step: int = 0, mask_prob: float = 0.20):
    need_br = mode in ('cd_jepa', 'direct')
    b = ds.sample_policy(batch_size, rng, device, augment=True, include_cf_bridge=need_br)
    B = b['act'].shape[0]
    act_win = b['act']
    eps = torch.randn_like(act_win)
    z_pol = model.encoder(b['pc0'], b['st0'], b['task_id'])

    if mode in ('action', 'aux'):
        tau = torch.rand(B, device=device)
        x = (1.0 - tau[:, None, None]) * act_win + tau[:, None, None] * eps
        v = model.dit(x, tau, z_pol, b['dt_stride'])
        loss = _ms_loss(v, act_win - eps)
        return loss, dict(v_act=round(loss.item(), 4), mp=0.0)

    model.wm_encoder.eval(); model.world.eval(); model.belief_filter.eval()
    with torch.no_grad():
        z_wm = model.wm_encoder(b['pc0'], b['st0'], b['task_id'])
        mu_psi, sigma_psi, prec_t, _ = model.belief_filter(b['pc0'], b['st0'])
        cur_r = model.current_fut_repr(z_wm)

    # 1. Pure Full-Interval Base Flow across 100% of tau in [0, 1] (ZERO phase-split corruption!)
    tau = torch.rand(B, device=device)
    x_base = (1.0 - tau[:, None, None]) * act_win + tau[:, None, None] * eps
    act_m = (torch.rand(B, device=device) >= mask_prob).to(x_base.dtype)
    v_base = model.dit(x_base, tau, z_pol, b['dt_stride'], mu_psi=mu_psi, sigma_psi=sigma_psi, active_mask=act_m)
    loss_base = _ms_loss(v_base, act_win - eps)

    # 2. Orthogonal Tangent-Manifold Counterfactual Projector Loss (`z_pol` & base `dit` strictly detached!)
    n_cf = max(B // 2, 16)
    tau_cf = 0.16 + 0.64 * torch.rand(n_cf, device=device)
    a_bad = b['act_bad'][:n_cf]
    eps_cf = eps[:n_cf]
    x_cf = (1.0 - tau_cf[:, None, None]) * a_bad + tau_cf[:, None, None] * eps_cf

    with torch.no_grad():
        zp_d = z_pol[:n_cf].detach()
        vb_cf = model.dit(x_cf, tau_cf, zp_d, b['dt_stride'][:n_cf], mu_psi=mu_psi[:n_cf], sigma_psi=sigma_psi[:n_cf])
    g_diag = model.world.compute_counterfactual_guidance(
        z_wm[:n_cf], mu_psi[:n_cf], sigma_psi[:n_cf], prec_t[:n_cf], cur_r[:n_cf],
        x_cf, vb_cf, tau_cf, b['task_id'][:n_cf], b['dt_stride'][:n_cf],
    )
    diff_w = act_win[:n_cf] - g_diag['a0'].to(act_win.dtype)
    d_star = diff_w / diff_w.norm(dim=(1, 2), keepdim=True).clamp(min=1e-4)

    d_cd, log_w = model.dit.project_counterfactual_dir(
        x_cf, g_diag['a0'].to(x_cf.dtype), g_diag['d_pot'].to(x_cf.dtype),
        tau_cf, zp_d, b['dt_stride'][:n_cf], mu_psi[:n_cf], sigma_psi[:n_cf],
        g_diag['fb_raw'].to(x_cf.dtype),
    )
    cos_align = (d_cd * d_star).sum(dim=(1, 2)).mean()
    loss_mp = (1.0 - cos_align) + 0.35 * F.smooth_l1_loss(d_cd, d_star) + 0.03 * log_w.pow(2).mean()

    return loss_base + 0.35 * loss_mp, dict(v_act=round(loss_base.item(), 4), mp=round(loss_mp.item(), 4))


def eval_ms_cd_val(model: CDJEPAManiSkillPolicy, val_ds: ManiSkillCDDataset, device, mode):
    model.eval()
    rng = np.random.default_rng(999)
    wp4, wp4_msk, cos_raw, cos_proj = [], [], [], []
    for _ in range(6):
        b = val_ds.sample_policy(32, rng, device, augment=False, include_cf_bridge=(mode in ('cd_jepa', 'direct')), fixed_exec=2)
        obs = (b['pc0'], b['st0'])
        gen = torch.Generator(device=device).manual_seed(77)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            pa, _ = model.sample_cd_jepa(obs, b['task_id'], b['dt_stride'], steps=12, mask_jepa=False, generator=gen)
        wp4.append(F.mse_loss(pa.float()[:, :4], b['act'][:, :4]).item())
        if mode in ('cd_jepa', 'direct'):
            genm = torch.Generator(device=device).manual_seed(77)
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                pm, _ = model.sample_cd_jepa(obs, b['task_id'], b['dt_stride'], steps=12, mask_jepa=True, generator=genm)
                zp, zw, pcs, sts = model._encode_obs(obs, b['task_id'], b['dt_stride'], use_wm=True)
                mp, sp, pt, _ = model.belief_filter(pcs, sts)
                cr = model.current_fut_repr(zw)
                B = b['act'].shape[0]
                t_cf = torch.full((B,), 0.45, device=device)
                x_cf = 0.55 * b['act_bad'] + 0.45 * torch.randn_like(b['act'])
                vb = model.dit(x_cf, t_cf, zp, b['dt_stride'], mu_psi=mp, sigma_psi=sp)
            wp4_msk.append(F.mse_loss(pm.float()[:, :4], b['act'][:, :4]).item())
            g_diag = model.world.compute_counterfactual_guidance(
                zw, mp, sp, pt, cr, x_cf, vb, t_cf, b['task_id'], b['dt_stride']
            )
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                d_cd, _ = model.dit.project_counterfactual_dir(
                    x_cf, g_diag['a0'].to(x_cf.dtype), g_diag['d_pot'].to(x_cf.dtype),
                    t_cf, zp, b['dt_stride'], mp, sp, g_diag['fb_raw'].to(x_cf.dtype),
                )
            diff_w = b['act'] - g_diag['a0'].to(b['act'].dtype)
            d_star = diff_w / diff_w.norm(dim=(1, 2), keepdim=True).clamp(min=1e-4)
            cos_raw.append((g_diag['d_pot_unit'].float() * d_star.float()).sum(dim=(1, 2)).mean().item())
            cos_proj.append((d_cd.float() * d_star.float()).sum(dim=(1, 2)).mean().item())
    model.train()
    res = {'val_wp4': round(float(np.mean(wp4)), 5)}
    if wp4_msk:
        res['val_wp4_msk'] = round(float(np.mean(wp4_msk)), 5)
        res['val_cos_raw'] = round(float(np.mean(cos_raw)), 4)
        res['val_cos_proj'] = round(float(np.mean(cos_proj)), 4)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('action', 'aux', 'direct', 'cd_jepa'), required=True)
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--stack-rft-dir', type=Path,
                   default=Path('data/external_raw/data_stack_rft_v2'))
    p.add_argument('--pick-rft-dir', type=Path,
                   default=Path('data/external_raw/data_pick_rft_v2'))
    p.add_argument('--init-enc-from-aux', type=Path, default=None)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pretrain-steps', type=int, default=3500)
    p.add_argument('--policy-steps', type=int, default=11000)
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

    def _merge(base_t, base_c, add_t, add_c):
        off = len(base_t)
        base_t.extend(add_t)
        for k, v in add_c.items():
            base_c[k] = [x + off for x in v]

    fit_tr, fit_cf = list(p4_tr), dict(p4_cf)
    _merge(fit_tr, fit_cf, st_fit, st_cf)
    _merge(fit_tr, fit_cf, pk_fit, pk_cf)

    val_tr, val_cf = list(st_val), dict(st_vcf)
    _merge(val_tr, val_cf, pk_val, pk_vcf)

    fit_ds = ManiSkillCDDataset(fit_tr, fit_cf)
    val_ds = ManiSkillCDDataset(val_tr, val_cf)
    st_m, st_s, ph_m, ph_s = compute_norm_stats(fit_tr)

    model = CDJEPAManiSkillPolicy(mode=a.mode, dim=320, depth=6, horizon=HORIZON_MS_CD, num_horizons=4).to(device)
    model.set_norm_stats(st_m, st_s, ph_m, ph_s)
    print(f"[MS-CD-{a.mode}] Loaded fit={len(fit_tr)} (stack_pol={len(fit_ds.policy_by_task[0])}, "
          f"pick_pol={len(fit_ds.policy_by_task[1])}, cf_bif={len(fit_ds.cf_bifurc)}) | "
          f"Params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    rng = np.random.default_rng(a.seed)

    if a.mode in ('cd_jepa', 'direct', 'aux') and a.pretrain_steps > 0:
        wm_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('dit.')]
        opt1 = torch.optim.AdamW(wm_p, lr=a.lr, weight_decay=1e-4)
        for step in range(1, a.pretrain_steps + 1):
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss, ld = ms_cd_stage1_step(model, fit_ds, rng, device, a.batch_size, a.mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm_p, 2.0)
            opt1.step()
            if a.mode in ('cd_jepa', 'aux'):
                model.update_ema(decay=0.994)
            if step % 500 == 0 or step == a.pretrain_steps:
                print(f"[MS-CD-{a.mode}] stage1 {step}/{a.pretrain_steps} loss={loss.item():.4f} {ld} ({time.time()-t0:.0f}s)", flush=True)
        model.freeze_world_snapshot()

    if a.init_enc_from_aux is not None and a.init_enc_from_aux.exists() and a.mode in ('cd_jepa', 'direct'):
        aux_sd = torch.load(a.init_enc_from_aux, map_location=device, weights_only=False)['weights']
        enc_sd = {k[len('encoder.'):]: v.clone() for k, v in aux_sd.items() if k.startswith('encoder.')}
        model.encoder.load_state_dict(enc_sd, strict=True)
        dit_cur = model.dit.state_dict()
        for k, v in aux_sd.items():
            if k.startswith('dit.'):
                dk = k[len('dit.'):]
                if dk in dit_cur and dit_cur[dk].shape == v.shape:
                    dit_cur[dk] = v.clone()
        model.dit.load_state_dict(dit_cur, strict=True)
        print(f"[MS-CD-{a.mode}] WARM-STARTED CLEAN ENCODER + BASE DIT FROM {a.init_enc_from_aux.name}!", flush=True)

    base_lr = a.lr * 0.45 if (a.init_enc_from_aux is not None and a.mode in ('cd_jepa', 'direct')) else a.lr
    enc_lr = a.lr * 0.35 if a.mode in ('cd_jepa', 'direct', 'aux') else a.lr
    dit_base_p = [p for n, p in model.dit.named_parameters() if not n.startswith(('riem_', 'mp_', 'belief_'))]
    dit_cd_p = [p for n, p in model.dit.named_parameters() if n.startswith(('riem_', 'mp_', 'belief_'))]
    pol_p = list(model.encoder.parameters()) + dit_base_p + dit_cd_p
    opt2 = torch.optim.AdamW([
        {'params': list(model.encoder.parameters()), 'lr': enc_lr},
        {'params': dit_base_p, 'lr': base_lr},
        {'params': dit_cd_p, 'lr': a.lr},
    ], weight_decay=1e-4)
    ema_m = copy.deepcopy(model).eval()
    for p_e in ema_m.parameters():
        p_e.requires_grad_(False)

    best_sc, hist = 1e9, []
    for step in range(1, a.policy_steps + 1):
        opt2.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            loss, pd = ms_cd_stage2_step(model, fit_ds, rng, device, a.batch_size, a.mode, step=step)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol_p, 2.0)
        opt2.step()
        update_ema(ema_m, model, decay=min(0.995, (1.0 + step) / (10.0 + step)))
        if step % 2000 == 0 or step == a.policy_steps:
            vm = eval_ms_cd_val(ema_m, val_ds, device, a.mode)
            hist.append(dict(step=step, elapsed_s=round(time.time() - t0, 1), **pd, **vm))
            print(f"[MS-CD-{a.mode}] stage2 {step}/{a.policy_steps} {pd} {vm} ({time.time()-t0:.0f}s)", flush=True)
            sc = vm['val_wp4'] - 0.015 * vm.get('val_cos_proj', 0.0)
            if sc < best_sc:
                best_sc = sc
                torch.save(dict(version='ms_cd_jepa_v2', mode=a.mode, weights=ema_m.state_dict(), val=vm),
                           a.out / f'{a.mode}_best.pt')

    (a.out / f'{a.mode}_history.json').write_text(json.dumps(hist, indent=2), encoding='utf-8')
    print(f"[MS-CD-{a.mode}] DONE in {time.time()-t0:.1f}s best={best_sc:.5f}", flush=True)


if __name__ == '__main__':
    main()
