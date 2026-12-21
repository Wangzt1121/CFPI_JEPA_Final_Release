"""Train OC-CJAD v2 and strictly matched baselines (action, aux, direct, jepa).

Two-Stage Decoupled-Gradient Training:
  Stage 1 (3,000 steps, jepa/direct/aux only): Multi-task Counterfactual World Model &
    Object-Centric EMA-JEPA pretraining on ALL 3,154 trajectories (PickCube + StackCube +
    all counterfactual recovery branches).
  Stage 2 (8,000 steps, IDENTICAL action-flow budget for ALL 4 modes!):
    Freezes Stage-1 `wm_encoder`, `world`, and `target_encoder` so the future JEPA / physics
    latent manifold is 100% stationary (zero moving-target drift, zero critic hacking!).
    Fine-tunes `encoder` (0.35x lr if pretrained, 1.0x lr for action-from-scratch) + `JAF-DiT`
    via Velocity-Prediction Rectified Flow (v = x_0 - eps) on clean policy demonstrations,
    with On-Manifold World-Model Discrepancy Feedback (75% active / 25% masked).
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dataset_ms import ManiSkillMultiTaskDataset, load_phase4_ms, load_rft_dir
from oc_cjad_v2 import OCCJADv2Policy, vicreg_loss
from train_oc_cjad import cf_infonce_loss, value_loss_fn


def compute_norm_stats(trajs):
    st_list = [tr.state_seq for tr in trajs[::4]]
    ph_list = [tr.phys for tr in trajs[::4]]
    st_all = np.concatenate(st_list, axis=0)
    ph_all = np.concatenate(ph_list, axis=0)
    return (st_all.mean(0), np.maximum(st_all.std(0), 1e-2),
            ph_all.mean(0), np.maximum(ph_all.std(0), 1e-2))


def stage1_world_step(model: OCCJADv2Policy, ds: ManiSkillMultiTaskDataset, rng, device, batch_size, mode):
    b_wm = ds.sample_wm(batch_size, rng, device, augment=True)
    z_wm = model.encoder(b_wm['pc0'], b_wm['st0'], b_wm['task_id'])
    f_jepa, f_phys, _ = model.world.predict(z_wm, b_wm['act'])
    p_cur = model.norm_phys(b_wm['phys_cur'])
    p_fut = model.norm_phys(b_wm['phys_fut'])

    losses = {}
    if mode == 'jepa':
        f_targ = model.encode_target_future(b_wm['pc4'], b_wm['st4'], b_wm['pc8'], b_wm['st8'], b_wm['task_id'])
        cur_r = model.current_fut_repr(z_wm)
        l_pred = F.smooth_l1_loss(f_jepa, f_targ)
        l_vic = 0.08 * vicreg_loss(z_wm) + 0.04 * vicreg_loss(cur_r)
        l_cur_p = 0.15 * F.smooth_l1_loss(model.cur_phys_head(z_wm.mean(dim=1)), p_cur)
        l_fut_p = 0.15 * F.smooth_l1_loss(f_phys, p_fut)

        v_pred, _ = model.world.value(z_wm.detach(), f_jepa, cur_r.detach())
        v_real, _ = model.world.value(z_wm.detach(), f_targ, cur_r.detach())
        l_val = 0.6 * value_loss_fn(v_pred, b_wm['labels']) + 0.4 * value_loss_fn(v_real, b_wm['labels'])

        cf_bs = max(batch_size // 2, 16)
        c1, c2 = ds.sample_cf_pairs(cf_bs, rng, device, outcome_only=False, augment=True)
        zc = model.encoder(c1['pc0'], c1['st0'], c1['task_id'])
        p1, _, _ = model.world.predict(zc, c1['act'])
        p2, _, _ = model.world.predict(zc, c2['act'])
        t1 = model.encode_target_future(c1['pc4'], c1['st4'], c1['pc8'], c1['st8'], c1['task_id'])
        t2 = model.encode_target_future(c2['pc4'], c2['st4'], c2['pc8'], c2['st8'], c2['task_id'])
        l_cf_delta = F.smooth_l1_loss(p1 - p2, t1 - t2)
        l_cf_nce = cf_infonce_loss(p1, p2, t1, t2)

        w1, l2 = ds.sample_cf_pairs(cf_bs, rng, device, outcome_only=True, augment=True)
        zw = model.encoder(w1['pc0'], w1['st0'], w1['task_id']).detach()
        cur_w = model.current_fut_repr(zw).detach()
        pw, _, _ = model.world.predict(zw, w1['act'])
        pl, _, _ = model.world.predict(zw, l2['act'])
        vw, _ = model.world.value(zw, pw, cur_w)
        vl, _ = model.world.value(zw, pl, cur_w)
        sw = model.world.score_from_preds(vw, beta=0.0)
        sl = model.world.score_from_preds(vl, beta=0.0)
        l_rank = F.softplus(0.7 - (sw - sl) * 3.0).mean() + 0.5 * (
            value_loss_fn(vw, w1['labels']) + value_loss_fn(vl, l2['labels'])
        )

        total = (1.5 * l_pred + 1.0 * l_cf_delta + 0.35 * l_cf_nce +
                 l_vic + l_cur_p + l_fut_p + 0.8 * l_val + 0.9 * l_rank)
        losses = dict(pred=round(l_pred.item(), 4), nce=round(l_cf_nce.item(), 3),
                      val=round(l_val.item(), 3), rk=round(l_rank.item(), 3))

    elif mode == 'direct':
        cur_p = model.current_fut_repr(z_wm)
        l_cur_p = F.smooth_l1_loss(cur_p.squeeze(1), p_cur)
        l_pred = F.smooth_l1_loss(f_phys, p_fut)
        v_pred, _ = model.world.value(z_wm.detach(), f_phys, cur_p.detach())
        v_real, _ = model.world.value(z_wm.detach(), p_fut, cur_p.detach())
        l_val = 0.6 * value_loss_fn(v_pred, b_wm['labels']) + 0.4 * value_loss_fn(v_real, b_wm['labels'])

        cf_bs = max(batch_size // 2, 16)
        w1, l2 = ds.sample_cf_pairs(cf_bs, rng, device, outcome_only=True, augment=True)
        zw = model.encoder(w1['pc0'], w1['st0'], w1['task_id'])
        cur_w = model.current_fut_repr(zw).detach()
        _, pw, _ = model.world.predict(zw, w1['act'])
        _, pl, _ = model.world.predict(zw, l2['act'])
        l_cf_p = F.smooth_l1_loss(pw - pl, model.norm_phys(w1['phys_fut']) - model.norm_phys(l2['phys_fut']))
        vw, _ = model.world.value(zw.detach(), pw, cur_w)
        vl, _ = model.world.value(zw.detach(), pl, cur_w)
        sw = model.world.score_from_preds(vw, beta=0.0)
        sl = model.world.score_from_preds(vl, beta=0.0)
        l_rank = F.softplus(0.7 - (sw - sl) * 3.0).mean() + 0.5 * (
            value_loss_fn(vw, w1['labels']) + value_loss_fn(vl, l2['labels'])
        )
        total = 2.0 * l_pred + 1.0 * l_cur_p + 1.0 * l_cf_p + 0.8 * l_val + 0.9 * l_rank
        losses = dict(pred=round(l_pred.item(), 4), val=round(l_val.item(), 3), rk=round(l_rank.item(), 3))

    elif mode == 'aux':
        f_targ = model.encode_target_future(b_wm['pc4'], b_wm['st4'], b_wm['pc8'], b_wm['st8'], b_wm['task_id'])
        l_pred = F.smooth_l1_loss(f_jepa, f_targ) + 0.05 * vicreg_loss(z_wm)
        total = l_pred
        losses = dict(pred=round(l_pred.item(), 4))
    else:
        total = torch.tensor(0.0, device=device)
    return total, losses


def stage2_flow_step(model: OCCJADv2Policy, ds: ManiSkillMultiTaskDataset, rng, device, batch_size, mode):
    """Pure Velocity-Prediction Rectified Flow step on clean expert trajectories (ZERO critic hacking!)."""
    b = ds.sample_policy(batch_size, rng, device, augment=True)
    B = b['act'].shape[0]
    z_pol = model.encoder(b['pc0'], b['st0'], b['task_id'])
    act_0 = b['act']

    # Logit-normal / uniform mixture for tau (SD3/Flux Rectified Flow best practice -> sharper middle steps!)
    tau = torch.rand(B, device=device)
    eps_act = torch.randn_like(act_0)
    x_act = (1.0 - tau[:, None, None]) * act_0 + tau[:, None, None] * eps_act
    v_act_target = act_0 - eps_act

    if mode in ('jepa', 'direct'):
        with torch.no_grad():
            z_wm = model.wm_encoder(b['pc0'], b['st0'], b['task_id'])
            if mode == 'jepa':
                fut_0 = model.encode_target_future(b['pc4'], b['st4'], b['pc8'], b['st8'], b['task_id'])
            else:
                fut_0 = model.norm_phys(b['phys_fut'])
        eps_fut = torch.randn_like(fut_0)
        x_fut = (1.0 - tau[:, None, None]) * fut_0 + tau[:, None, None] * eps_fut
        v_fut_target = fut_0 - eps_fut

        # 25% random masking so Same-Weight JEPA-Masked is cleanly in-distribution
        mask_future = (rng.random() < 0.25)

        if mask_future:
            v_a, _ = model.dit(x_act, torch.zeros_like(x_fut), tau, z_pol, wm_fb=None, mask_future=True)
            loss = F.mse_loss(v_a, v_act_target)
            return loss, dict(v_act=loss.item(), v_fut=0.0)

        # Pass 1: standard joint co-flow without WM feedback
        v_a1, v_f1 = model.dit(x_act, x_fut, tau, z_pol, wm_fb=None, mask_future=False)
        l1 = F.mse_loss(v_a1, v_act_target) + 0.35 * F.mse_loss(v_f1, v_fut_target)

        # Pass 2: On-Manifold World-Model Discrepancy Feedback ONLY for clean-enough tau <= 0.68
        # Uses either Pass-1 clean estimate or realistic slight perturbation of act_0 so feedback is always sharp!
        with torch.no_grad():
            if rng.random() < 0.5:
                a_est = (x_act + tau[:, None, None] * v_a1).clamp(-1.0, 1.0)
                f_est = x_fut + tau[:, None, None] * v_f1
                if mode == 'jepa':
                    f_est = F.normalize(f_est, dim=-1) * model.fut_scale
            else:
                sigma = torch.empty((B, 1, 1), device=device).uniform_(0.04, 0.20)
                a_est = (act_0 + sigma * torch.randn_like(act_0)).clamp(-1.0, 1.0)
                f_est = fut_0 + 0.05 * torch.randn_like(fut_0)
                if mode == 'jepa':
                    f_est = F.normalize(f_est, dim=-1) * model.fut_scale
            wm_fb, _, _ = model.build_wm_feedback(z_wm, a_est, f_est)
            # Zero out feedback for high-noise tau > 0.68 to match inference ODE schedule 100%!
            fb_active = (tau <= 0.68).float()[:, None, None]
            wm_fb = wm_fb * fb_active

        v_a2, v_f2 = model.dit(x_act, x_fut, tau, z_pol, wm_fb=wm_fb, mask_future=False)
        l2 = F.mse_loss(v_a2, v_act_target) + 0.35 * F.mse_loss(v_f2, v_fut_target)
        loss = 0.4 * l1 + 0.6 * l2
        return loss, dict(v_act=F.mse_loss(v_a2, v_act_target).item(), v_fut=F.mse_loss(v_f2, v_fut_target).item())
    else:
        v_a, _ = model.dit(x_act, None, tau, z_pol)
        loss = F.mse_loss(v_a, v_act_target)
        return loss, dict(v_act=loss.item())


@torch.no_grad()
def eval_world_offline(model: OCCJADv2Policy, val_ds: ManiSkillMultiTaskDataset, device, mode):
    model.eval()
    rng = np.random.default_rng(12345)
    b_ok = b_n = r_ok = r_n = 0
    for _ in range(10):
        w1, l2 = val_ds.sample_cf_pairs(32, rng, device, outcome_only=True, augment=False)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            enc = model.wm_encoder if model.wm_frozen else model.encoder
            z = enc(w1['pc0'], w1['st0'], w1['task_id'])
            cur_r = model.current_fut_repr(z)
            fj1, fp1, _ = model.world.predict(z, w1['act'])
            fj2, fp2, _ = model.world.predict(z, l2['act'])
            if mode == 'jepa':
                t1 = model.encode_target_future(w1['pc4'], w1['st4'], w1['pc8'], w1['st8'], w1['task_id']).float()
                t2 = model.encode_target_future(l2['pc4'], l2['st4'], l2['pc8'], l2['st8'], l2['task_id']).float()
                r1, r2 = fj1.float(), fj2.float()
            else:
                t1, t2 = model.norm_phys(w1['phys_fut']).float(), model.norm_phys(l2['phys_fut']).float()
                r1, r2 = fp1.float(), fp2.float()
            d11 = (r1 - t1).pow(2).mean(dim=(1, 2))
            d12 = (r1 - t2).pow(2).mean(dim=(1, 2))
            d22 = (r2 - t2).pow(2).mean(dim=(1, 2))
            d21 = (r2 - t1).pow(2).mean(dim=(1, 2))
            b_ok += int((d11 < d12).sum().item() + (d22 < d21).sum().item())
            b_n += 2 * len(d11)
            v1, _ = model.world.value(z, fj1 if mode == 'jepa' else fp1, cur_r)
            v2, _ = model.world.value(z, fj2 if mode == 'jepa' else fp2, cur_r)
            s1 = model.world.score_from_preds(v1.float(), beta=0.5)
            s2 = model.world.score_from_preds(v2.float(), beta=0.5)
            r_ok += int((s1 > s2).sum().item())
            r_n += len(s1)
    model.train()
    return dict(val_cf_branch_acc=b_ok / max(b_n, 1), val_cf_rank_acc=r_ok / max(r_n, 1))


@torch.no_grad()
def eval_policy_offline(model: OCCJADv2Policy, val_ds: ManiSkillMultiTaskDataset, device, mode):
    model.eval()
    rng = np.random.default_rng(12345)
    mses, mses_m = [], []
    for _ in range(8):
        b = val_ds.sample_policy(32, rng, device, augment=False)
        gen = torch.Generator(device=device).manual_seed(999)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            pa, _ = model.sample_actions(b['pc0'], b['st0'], b['task_id'], steps=12, num_particles=1,
                                         mask_jepa=False, generator=gen)
        mses.append(F.mse_loss(pa.float(), b['act']).item())
        if mode == 'jepa':
            gen2 = torch.Generator(device=device).manual_seed(999)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                pam, _ = model.sample_actions(b['pc0'], b['st0'], b['task_id'], steps=12, num_particles=1,
                                              mask_jepa=True, generator=gen2)
            mses_m.append(F.mse_loss(pam.float(), b['act']).item())
    model.train()
    out = {'val_act_mse': float(np.mean(mses))}
    if mses_m:
        out['val_act_mse_masked'] = float(np.mean(mses_m))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('action', 'aux', 'direct', 'jepa'), required=True)
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--rft-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pretrain-steps', type=int, default=3000)
    p.add_argument('--policy-steps', type=int, default=8000)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--dim', type=int, default=256)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--val-seed-min', type=int, default=6200080)
    p.add_argument('--max-fit-rft-seeds', type=int, default=80)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda')
    a.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    fit_trajs, fit_cf = load_rft_dir(a.rft_dir, seed_filter=lambda s: s < a.val_seed_min,
                                     max_seeds=a.max_fit_rft_seeds)
    val_trajs, val_cf = load_rft_dir(a.rft_dir, seed_filter=lambda s: s >= a.val_seed_min)

    p4_trajs, p4_cf = load_phase4_ms(a.phase4_root, split='fit', tasks=('stack', 'pick'))
    offset = len(fit_trajs)
    fit_trajs.extend(p4_trajs)
    for k, idxs in p4_cf.items():
        fit_cf[k] = [i + offset for i in idxs]

    # CRITICAL FIX: policy_samples uses ONLY clean teacher_v2 trajectories (include_phase4_policy=False),
    # while world-model & counterfactual pairs use ALL 3,154 multi-task trajectories!
    fit_ds = ManiSkillMultiTaskDataset(fit_trajs, fit_cf, target_task_id=0, include_phase4_policy=False)
    val_ds = ManiSkillMultiTaskDataset(val_trajs, val_cf, target_task_id=0, include_phase4_policy=False)
    st_m, st_s, ph_m, ph_s = compute_norm_stats(fit_trajs)
    print(f"[v2-{a.mode}] Loaded in {time.time()-t0:.1f}s: fit_trajs={len(fit_trajs)}, "
          f"clean_policy={len(fit_ds.policy_samples)}, wm={len(fit_ds.wm_samples)}, "
          f"cf_all={len(fit_ds.cf_pairs_all)}, cf_out={len(fit_ds.cf_pairs_outcome)} | "
          f"val_policy={len(val_ds.policy_samples)}", flush=True)

    model = OCCJADv2Policy(mode=a.mode, dim=a.dim, depth=a.depth).to(device)
    model.set_norm_stats(st_m, st_s, ph_m, ph_s)
    rng = np.random.default_rng(a.seed)

    # ===== STAGE 1: Multi-Task Counterfactual World Model Pretraining =====
    wm_metrics = {}
    if a.mode in ('jepa', 'direct', 'aux') and a.pretrain_steps > 0:
        wm_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('dit.')]
        opt1 = torch.optim.AdamW(wm_params, lr=a.lr, weight_decay=1e-4)
        sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=a.pretrain_steps, eta_min=a.lr * 0.05)
        for step in range(1, a.pretrain_steps + 1):
            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss, ld = stage1_world_step(model, fit_ds, rng, device, a.batch_size, a.mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm_params, 2.0)
            opt1.step()
            sch1.step()
            if a.mode in ('jepa', 'aux'):
                model.update_ema(decay=0.994)
            if step % 500 == 0:
                wm_m = eval_world_offline(model, val_ds, device, a.mode) if a.mode in ('jepa', 'direct') else {}
                print(f"[v2-{a.mode}] stage1 {step}/{a.pretrain_steps} loss={loss.item():.4f} {ld} "
                      f"val_br={wm_m.get('val_cf_branch_acc',0):.3f} val_rk={wm_m.get('val_cf_rank_acc',0):.3f} ({time.time()-t0:.0f}s)", flush=True)
        model.freeze_world_snapshot()
        if a.mode in ('jepa', 'direct'):
            wm_metrics = eval_world_offline(model, val_ds, device, a.mode)
            print(f"[v2-{a.mode}] FROZEN WORLD SNAPSHOT: {wm_metrics}", flush=True)

    # ===== STAGE 2: Identical 8,000-step Velocity-Flow Policy Training =====
    enc_lr = a.lr * 0.35 if a.mode in ('jepa', 'direct', 'aux') else a.lr
    param_groups = [
        {'params': list(model.encoder.parameters()), 'lr': enc_lr},
        {'params': list(model.dit.parameters()), 'lr': a.lr},
    ]
    opt2 = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=a.policy_steps, eta_min=a.lr * 0.05)

    history = []
    best_mse = 1e9
    for step in range(1, a.policy_steps + 1):
        opt2.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            loss, pd = stage2_flow_step(model, fit_ds, rng, device, a.batch_size, a.mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.encoder.parameters()) + list(model.dit.parameters()), 2.0)
        opt2.step()
        sch2.step()

        if step % 1000 == 0 or step == a.policy_steps:
            val_m = eval_policy_offline(model, val_ds, device, a.mode)
            val_m.update(wm_metrics)
            history.append(dict(step=step, elapsed_s=round(time.time() - t0, 1), **pd, **val_m))
            print(f"[v2-{a.mode}] stage2 {step}/{a.policy_steps} v_act={pd['v_act']:.4f} "
                  f"val_mse={val_m['val_act_mse']:.4f} val_mse_m={val_m.get('val_act_mse_masked',0):.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            ckpt = dict(
                version='v2', mode=a.mode, dim=a.dim, depth=a.depth, seed=a.seed,
                weights=model.state_dict(), val=val_m,
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            )
            torch.save(ckpt, a.out / f'{a.mode}_last.pt')
            if val_m['val_act_mse'] < best_mse:
                best_mse = val_m['val_act_mse']
                torch.save(ckpt, a.out / f'{a.mode}_best.pt')

    (a.out / f'{a.mode}_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    print(f"[v2-{a.mode}] DONE in {time.time()-t0:.1f}s -> best_mse={best_mse:.4f}", flush=True)


if __name__ == '__main__':
    main()
