"""Train OC-CJAD and matched baselines (action, aux, direct, jepa) on identical data.

All modes share the exact same 3D Object-Centric Point-Patch Encoder, DiT capacity,
observation history (T_o=4), action horizon (H=8), total update budget, and dataset access.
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
from oc_cjad import OCCJADPolicy, vicreg_loss


def cf_infonce_loss(pred1, pred2, targ1, targ2, temp=0.15):
    p1 = F.normalize(pred1.reshape(pred1.shape[0], -1), dim=-1)
    p2 = F.normalize(pred2.reshape(pred2.shape[0], -1), dim=-1)
    t1 = F.normalize(targ1.reshape(targ1.shape[0], -1), dim=-1)
    t2 = F.normalize(targ2.reshape(targ2.shape[0], -1), dim=-1)

    B = p1.shape[0]
    pos1 = (p1 * t1).sum(dim=-1) / temp
    neg1 = (p1 * t2).sum(dim=-1) / temp
    pos2 = (p2 * t2).sum(dim=-1) / temp
    neg2 = (p2 * t1).sum(dim=-1) / temp
    pair_loss = 0.5 * (
        F.softplus(neg1 - pos1 + 0.5).mean() +
        F.softplus(neg2 - pos2 + 0.5).mean()
    )
    P = torch.cat([p1, p2], dim=0)
    T = torch.cat([t1, t2], dim=0)
    logits = (P @ T.T) / temp
    labels = torch.arange(2 * B, device=P.device)
    return pair_loss + 0.25 * F.cross_entropy(logits, labels)


def value_loss_fn(v_preds, labels):
    B, E, _ = v_preds.shape
    lab = labels.unsqueeze(1).expand(-1, E, -1)
    bce_end = F.binary_cross_entropy_with_logits(v_preds[..., 0], lab[..., 0])
    bce_g4 = F.binary_cross_entropy_with_logits(v_preds[..., 1], lab[..., 1])
    bce_g8 = F.binary_cross_entropy_with_logits(v_preds[..., 2], lab[..., 2])
    reg_p = F.smooth_l1_loss(v_preds[..., 3:5], lab[..., 3:5])
    return 1.2 * bce_end + 0.4 * (bce_g4 + bce_g8) + 0.6 * reg_p


def world_step(model: OCCJADPolicy, ds: ManiSkillMultiTaskDataset, rng, device, batch_size, mode):
    b_wm = ds.sample_wm(batch_size, rng, device, augment=True)
    z_wm = model.encoder(b_wm['pc0'], b_wm['st0'], b_wm['task_id'])
    f_jepa, f_phys, _ = model.world.predict(z_wm, b_wm['act'])

    losses = {}
    if mode == 'jepa':
        f_targ = model.encode_target_future(b_wm['pc4'], b_wm['st4'], b_wm['pc8'], b_wm['st8'], b_wm['task_id'])
        cur_r = model.current_fut_repr(z_wm)
        l_pred = F.smooth_l1_loss(f_jepa, f_targ)
        l_vic = 0.08 * vicreg_loss(z_wm) + 0.04 * vicreg_loss(cur_r)
        l_cur_p = 0.15 * F.smooth_l1_loss(model.cur_phys_head(z_wm.mean(dim=1)), b_wm['phys_cur'])
        l_fut_p = 0.15 * F.smooth_l1_loss(f_phys, b_wm['phys_fut'])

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
        l_rank = F.softplus(0.6 - (sw - sl) * 3.0).mean() + 0.5 * (
            value_loss_fn(vw, w1['labels']) + value_loss_fn(vl, l2['labels'])
        )

        total = (1.5 * l_pred + 1.0 * l_cf_delta + 0.35 * l_cf_nce +
                 l_vic + l_cur_p + l_fut_p + 0.8 * l_val + 0.7 * l_rank)
        losses = dict(wm_pred=l_pred.item(), cf_delta=l_cf_delta.item(), cf_nce=l_cf_nce.item(),
                      val=l_val.item(), rank=l_rank.item())

    elif mode == 'direct':
        cur_p = model.current_fut_repr(z_wm)
        l_cur_p = F.smooth_l1_loss(cur_p.squeeze(1), b_wm['phys_cur'])
        l_pred = F.smooth_l1_loss(f_phys, b_wm['phys_fut'])
        v_pred, _ = model.world.value(z_wm.detach(), f_phys, cur_p.detach())
        v_real, _ = model.world.value(z_wm.detach(), b_wm['phys_fut'], cur_p.detach())
        l_val = 0.6 * value_loss_fn(v_pred, b_wm['labels']) + 0.4 * value_loss_fn(v_real, b_wm['labels'])

        cf_bs = max(batch_size // 2, 16)
        w1, l2 = ds.sample_cf_pairs(cf_bs, rng, device, outcome_only=True, augment=True)
        zw = model.encoder(w1['pc0'], w1['st0'], w1['task_id'])
        cur_w = model.current_fut_repr(zw).detach()
        _, pw, _ = model.world.predict(zw, w1['act'])
        _, pl, _ = model.world.predict(zw, l2['act'])
        l_cf_p = F.smooth_l1_loss(pw - pl, w1['phys_fut'] - l2['phys_fut'])
        vw, _ = model.world.value(zw.detach(), pw, cur_w)
        vl, _ = model.world.value(zw.detach(), pl, cur_w)
        sw = model.world.score_from_preds(vw, beta=0.0)
        sl = model.world.score_from_preds(vl, beta=0.0)
        l_rank = F.softplus(0.6 - (sw - sl) * 3.0).mean() + 0.5 * (
            value_loss_fn(vw, w1['labels']) + value_loss_fn(vl, l2['labels'])
        )
        total = 2.0 * l_pred + 1.0 * l_cur_p + 1.0 * l_cf_p + 0.8 * l_val + 0.7 * l_rank
        losses = dict(wm_pred=l_pred.item(), val=l_val.item(), rank=l_rank.item())

    elif mode == 'aux':
        f_targ = model.encode_target_future(b_wm['pc4'], b_wm['st4'], b_wm['pc8'], b_wm['st8'], b_wm['task_id'])
        l_pred = F.smooth_l1_loss(f_jepa, f_targ) + 0.05 * vicreg_loss(z_wm)
        total = l_pred
        losses = dict(wm_pred=l_pred.item())
    else:
        total = torch.tensor(0.0, device=device)
    return total, losses


def policy_step(model: OCCJADPolicy, ds: ManiSkillMultiTaskDataset, rng, device, batch_size, mode,
                wm_reg_weight: float = 0.25):
    """NOTE: caller keeps model.world frozen during policy_step + backward() so critic is never corrupted."""
    b = ds.sample_policy(batch_size, rng, device, augment=True)
    B = b['act'].shape[0]
    z_t = model.encoder(b['pc0'], b['st0'], b['task_id'])
    act_0 = b['act']

    tau = torch.rand(B, device=device)
    eps_act = torch.randn_like(act_0)
    noisy_act = (1.0 - tau[:, None, None]) * act_0 + tau[:, None, None] * eps_act

    losses = {}
    if mode in ('jepa', 'direct'):
        if mode == 'jepa':
            fut_0 = model.encode_target_future(b['pc4'], b['st4'], b['pc8'], b['st8'], b['task_id'])
        else:
            fut_0 = b['phys_fut']
        eps_fut = torch.randn_like(fut_0)
        noisy_fut = (1.0 - tau[:, None, None]) * fut_0 + tau[:, None, None] * eps_fut

        mask_future = (rng.random() < 0.25)

        pred_act_1, pred_fut_1 = model.dit(noisy_act, noisy_fut, tau, z_t, wm_fb=None, mask_future=mask_future)
        l_act_1 = F.smooth_l1_loss(pred_act_1, act_0)
        l_fut_1 = F.smooth_l1_loss(pred_fut_1, fut_0) if (not mask_future) else torch.tensor(0.0, device=device)

        if not mask_future:
            with torch.no_grad():
                wm_fb, _, _ = model.build_wm_feedback(z_t.detach(), pred_act_1.detach(), pred_fut_1.detach())
            pred_act_2, pred_fut_2 = model.dit(noisy_act, noisy_fut, tau, z_t, wm_fb=wm_fb, mask_future=False)
            l_act_2 = F.smooth_l1_loss(pred_act_2, act_0)
            l_fut_2 = F.smooth_l1_loss(pred_fut_2, fut_0)

            if wm_reg_weight > 0:
                fj_a, fp_a, _ = model.world.predict(z_t.detach(), pred_act_2)
                real_a = fj_a if mode == 'jepa' else fp_a
                l_wm_cons = F.smooth_l1_loss(real_a, fut_0.detach())
                cur_r = model.current_fut_repr(z_t.detach()).detach()
                v_a, _ = model.world.value(z_t.detach(), real_a, cur_r)
                l_wm_val = -model.world.score_from_preds(v_a, beta=0.3).mean()
                l_wm_reg = wm_reg_weight * (l_wm_cons + 0.15 * l_wm_val)
            else:
                l_wm_reg = torch.tensor(0.0, device=device)

            total = 0.5 * l_act_1 + 1.0 * l_act_2 + 0.4 * (l_fut_1 + l_fut_2) + l_wm_reg
            losses = dict(act=l_act_2.item(), fut=l_fut_2.item(), wm_reg=l_wm_reg.item())
        else:
            total = 1.5 * l_act_1
            losses = dict(act=l_act_1.item(), fut=0.0, wm_reg=0.0)
    else:
        pred_act, _ = model.dit(noisy_act, None, tau, z_t)
        l_act = F.smooth_l1_loss(pred_act, act_0)
        total = 1.5 * l_act
        losses = dict(act=l_act.item())
    return total, losses


@torch.no_grad()
def evaluate_offline(model: OCCJADPolicy, val_ds: ManiSkillMultiTaskDataset, device, mode):
    model.eval()
    rng = np.random.default_rng(12345)
    metrics = {}

    mses, mses_masked = [], []
    for _ in range(8):
        b = val_ds.sample_policy(32, rng, device, augment=False)
        gen = torch.Generator(device=device).manual_seed(999)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            pa, _ = model.sample_actions(b['pc0'], b['st0'], b['task_id'], steps=10, num_particles=1,
                                         mask_jepa=False, generator=gen)
        mses.append(F.mse_loss(pa.float(), b['act']).item())
        if mode == 'jepa':
            gen2 = torch.Generator(device=device).manual_seed(999)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                pam, _ = model.sample_actions(b['pc0'], b['st0'], b['task_id'], steps=10, num_particles=1,
                                              mask_jepa=True, generator=gen2)
            mses_masked.append(F.mse_loss(pam.float(), b['act']).item())
    metrics['val_act_mse'] = float(np.mean(mses))
    if mses_masked:
        metrics['val_act_mse_masked'] = float(np.mean(mses_masked))

    if mode in ('jepa', 'direct') and len(val_ds.cf_pairs_outcome) > 0:
        branch_ok, branch_n = 0, 0
        rank_ok, rank_n = 0, 0
        for _ in range(8):
            w1, l2 = val_ds.sample_cf_pairs(32, rng, device, outcome_only=True, augment=False)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                z = model.encoder(w1['pc0'], w1['st0'], w1['task_id'])
                cur_r = model.current_fut_repr(z)
                fj1, fp1, _ = model.world.predict(z, w1['act'])
                fj2, fp2, _ = model.world.predict(z, l2['act'])
                if mode == 'jepa':
                    t1 = model.encode_target_future(w1['pc4'], w1['st4'], w1['pc8'], w1['st8'], w1['task_id'])
                    t2 = model.encode_target_future(l2['pc4'], l2['st4'], l2['pc8'], l2['st8'], l2['task_id'])
                    r1, r2 = fj1.float(), fj2.float()
                    t1, t2 = t1.float(), t2.float()
                else:
                    t1, t2 = w1['phys_fut'], l2['phys_fut']
                    r1, r2 = fp1.float(), fp2.float()
                d11 = (r1 - t1).pow(2).mean(dim=(1, 2))
                d12 = (r1 - t2).pow(2).mean(dim=(1, 2))
                d22 = (r2 - t2).pow(2).mean(dim=(1, 2))
                d21 = (r2 - t1).pow(2).mean(dim=(1, 2))
                branch_ok += int((d11 < d12).sum().item() + (d22 < d21).sum().item())
                branch_n += 2 * len(d11)

                v1, _ = model.world.value(z, fj1 if mode == 'jepa' else fp1, cur_r)
                v2, _ = model.world.value(z, fj2 if mode == 'jepa' else fp2, cur_r)
                s1 = model.world.score_from_preds(v1.float(), beta=0.5)
                s2 = model.world.score_from_preds(v2.float(), beta=0.5)
                rank_ok += int((s1 > s2).sum().item())
                rank_n += len(s1)
        metrics['val_cf_branch_acc'] = branch_ok / max(branch_n, 1)
        metrics['val_cf_rank_acc'] = rank_ok / max(rank_n, 1)
    model.train()
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('action', 'aux', 'direct', 'jepa'), required=True)
    p.add_argument('--phase4-root', type=Path,
                   default=Path('data/external_raw'))
    p.add_argument('--rft-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pretrain-steps', type=int, default=2500)
    p.add_argument('--joint-steps', type=int, default=6000)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--dim', type=int, default=256)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--val-seed-min', type=int, default=6200080)
    p.add_argument('--max-fit-rft-seeds', type=int, default=80)
    p.add_argument('--no-phase4', action='store_true')
    p.add_argument('--wm-reg', type=float, default=0.25)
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

    if not a.no_phase4:
        p4_trajs, p4_cf = load_phase4_ms(a.phase4_root, split='fit', tasks=('stack', 'pick'))
        offset = len(fit_trajs)
        fit_trajs.extend(p4_trajs)
        for k, idxs in p4_cf.items():
            fit_cf[k] = [i + offset for i in idxs]

    fit_ds = ManiSkillMultiTaskDataset(fit_trajs, fit_cf, target_task_id=0, include_phase4_policy=True)
    val_ds = ManiSkillMultiTaskDataset(val_trajs, val_cf, target_task_id=0, include_phase4_policy=False)
    print(f"[{a.mode}] Loaded data in {time.time()-t0:.1f}s: fit_trajs={len(fit_trajs)}, "
          f"policy_samples={len(fit_ds.policy_samples)}, wm_samples={len(fit_ds.wm_samples)}, "
          f"cf_all={len(fit_ds.cf_pairs_all)}, cf_outcome={len(fit_ds.cf_pairs_outcome)} | "
          f"val_policy={len(val_ds.policy_samples)}, val_cf_out={len(val_ds.cf_pairs_outcome)}", flush=True)

    model = OCCJADPolicy(mode=a.mode, dim=a.dim, depth=a.depth).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{a.mode}] Trainable params: {n_params / 1e6:.2f}M", flush=True)

    rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total_steps = a.pretrain_steps + a.joint_steps
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=a.lr * 0.05)

    history = []
    if a.pretrain_steps > 0:
        for step in range(1, a.pretrain_steps + 1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                if a.mode in ('jepa', 'direct', 'aux'):
                    loss, ld = world_step(model, fit_ds, rng, device, a.batch_size, a.mode)
                else:
                    loss, ld = policy_step(model, fit_ds, rng, device, a.batch_size, a.mode, wm_reg_weight=0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if a.mode in ('jepa', 'aux'):
                model.update_ema(decay=0.992)
            if step % 500 == 0:
                print(f"[{a.mode}] pretrain {step}/{a.pretrain_steps} loss={loss.item():.4f} {ld} ({time.time()-t0:.0f}s)", flush=True)

    best_score = -1e9
    for step in range(1, a.joint_steps + 1):
        opt.zero_grad(set_to_none=True)
        # 1. Policy pass with world params strictly frozen (prevents critic corruption from wm_reg!)
        if model.world is not None:
            for p_w in model.world.parameters():
                p_w.requires_grad_(False)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            p_loss, pd = policy_step(model, fit_ds, rng, device, a.batch_size, a.mode,
                                     wm_reg_weight=a.wm_reg if step > 500 else 0.0)
        p_loss.backward()

        # 2. World-model pass with world params active
        wd = {}
        if a.mode in ('jepa', 'direct', 'aux'):
            for p_w in model.world.parameters():
                p_w.requires_grad_(True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                w_loss, wd = world_step(model, fit_ds, rng, device, max(a.batch_size // 2, 32), a.mode)
            (0.5 * w_loss).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if a.mode in ('jepa', 'aux'):
            model.update_ema(decay=0.996)

        if step % 1000 == 0 or step == a.joint_steps:
            val_m = evaluate_offline(model, val_ds, device, a.mode)
            rec = dict(step=step, elapsed_s=round(time.time() - t0, 1), **pd, **wd, **val_m)
            history.append(rec)
            print(f"[{a.mode}] joint {step}/{a.joint_steps} act={pd.get('act',0):.4f} "
                  f"val_mse={val_m['val_act_mse']:.4f} "
                  f"val_mse_m={val_m.get('val_act_mse_masked',0):.4f} "
                  f"cf_br={val_m.get('val_cf_branch_acc',0):.3f} "
                  f"cf_rk={val_m.get('val_cf_rank_acc',0):.3f} ({time.time()-t0:.0f}s)", flush=True)
            ckpt = dict(
                mode=a.mode, dim=a.dim, depth=a.depth, seed=a.seed,
                weights=model.state_dict(), val=val_m,
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            )
            torch.save(ckpt, a.out / f'{a.mode}_last.pt')
            score = -val_m['val_act_mse'] + 0.05 * val_m.get('val_cf_rank_acc', 0.0)
            if score > best_score:
                best_score = score
                torch.save(ckpt, a.out / f'{a.mode}_best.pt')

    (a.out / f'{a.mode}_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    print(f"[{a.mode}] DONE in {time.time()-t0:.1f}s -> {a.out / f'{a.mode}_best.pt'}", flush=True)


if __name__ == '__main__':
    main()
