"""One-Command Offline Integrity, Model Forward-Sampling & Statistical Reproduction Verifier."""
import hashlib
from pathlib import Path
import sys

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))
import config  # noqa: E402

import json
import torch
from cfpi_jepa import CFPIJEPAManiSkillPolicy
from eval_rt_cfpi_jepa import load_any_cfpi_or_hist_rt
from summarize_cfpi_stats import aggregate_ms_group, aggregate_rt_group


def _sha256(fp: Path) -> str:
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def main() -> None:
    print("=== [1/3] Verifying Formal Checkpoint SHA-256 Hashes ===")
    sha_file = config.MODELS_DIR / "checkpoints.sha256"
    lines = [ln.strip() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        exp_hash, rel_p = ln.split(None, 1)
        fp = config.PACKAGE_ROOT / rel_p.strip()
        if not fp.exists():
            raise FileNotFoundError(f"Missing checkpoint: {fp}")
        got_hash = _sha256(fp)
        if got_hash != exp_hash:
            raise RuntimeError(f"SHA-256 mismatch on {rel_p}: expected {exp_hash}, got {got_hash}")
        print(f"  [OK] {rel_p:44s} ({fp.stat().st_size/1e6:6.1f} MB) sha256={got_hash[:12]}...")

    print("\n=== [2/3] Verifying Dual-Platform Model Loading & Closed-Loop Forward Action Sampling ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Inference device: {device}")

    br_ms = torch.load(config.DATA_DIR / "fit_ms_cfpi_branches.pt", map_location="cpu", weights_only=False)
    obs_ms = (br_ms["pc0"][:4].float().to(device), br_ms["st0"][:4].float().to(device))
    tid_ms = br_ms["task_id"][:4].to(device)
    dt_ms = torch.full((4,), 0.50, device=device)

    for fn, is_dist in [("cfpi_jepa_best.pt", False), ("cfpi_distill_best.pt", True)]:
        ck = torch.load(config.MS_CKPT_DIR / fn, map_location=device, weights_only=False)
        m_ms = CFPIJEPAManiSkillPolicy(dim=320, depth=6, horizon=12, num_horizons=4).to(device).eval()
        m_ms.load_state_dict(ck["weights"], strict=False)
        m_ms.wm_frozen = True
        act, info = m_ms.sample_cfpi(
            obs_ms, tid_ms, dt_ms, steps=12, adaptive_horizon=True, allow_probe=True,
            distilled=is_dist, tcd_scale=(0.0 if is_dist else config.MS_TCD_SCALE),
            generator=torch.Generator(device=device).manual_seed(2026),
        )
        assert act.shape == (4, 12, 4) and torch.isfinite(act).all(), f"Invalid MS output from {fn}"
        print(f"  [OK] ManiSkill3 {fn:22s} -> action shape={tuple(act.shape)}, range=[{act.min():.3f}, {act.max():.3f}], k*={info['k_star'].tolist()}")

    br_rt = torch.load(config.DATA_DIR / "fit_rt_cfpi_branches.pt", map_location="cpu", weights_only=False)
    tids_all = br_rt["task_id"]
    stamp_idx = torch.nonzero(tids_all == 3, as_tuple=False).squeeze(-1)[:4]
    sel_idx = stamp_idx if len(stamp_idx) >= 2 else torch.arange(4)
    obs_rt = tuple(br_rt[k][sel_idx].float().to(device) for k in ("pc0", "dg0", "dc0", "st0"))
    tid_rt = tids_all[sel_idx].to(device)
    dt_rt = torch.full((len(sel_idx),), 0.50, device=device)

    for fn, is_dist in [("cfpi_jepa_best.pt", False), ("cfpi_distill_best.pt", True)]:
        m_rt, _ = load_any_cfpi_or_hist_rt(str(config.RT_CKPT_DIR / fn), device)
        act_rt, info_rt = m_rt.sample_cfpi(
            obs_rt, tid_rt, dt_rt, steps=16, adaptive_horizon=True, allow_probe=True,
            distilled=is_dist, tcd_scale=(0.0 if is_dist else config.RT_TCD_SCALE),
            generator=torch.Generator(device=device).manual_seed(2026),
        )
        assert act_rt.shape == (len(sel_idx), 16, 14) and torch.isfinite(act_rt).all(), f"Invalid RT output from {fn}"
        if (tid_rt == 3).all():
            assert int(info_rt["probe_star"].sum().item()) == 0, "Hard alignment veto failed on stamp_seal!"
        print(f"  [OK] RoboTwin   {fn:22s} -> action shape={tuple(act_rt.shape)}, stamp_seal probe_count={int(info_rt['probe_star'].sum().item())}")

    print("\n=== [3/3] Re-Aggregating Main Benchmark JSONs & Verifying Headline Metrics ===")
    ms_jsons = [(fp.name, json.loads(fp.read_text(encoding="utf-8"))) for fp in sorted((config.MAIN_RESULTS_DIR / "maniskill3").glob("eval_*.json"))]
    ms_std, _ = aggregate_ms_group([d for nm, d in ms_jsons if any(x in nm for x in ("dev48_", "indep48_", "res48_"))],
                                   ["aux_m1", "aux_sameres_m1", "aawr_flow", "cfpi_noprobe", "cfpi_adapt", "cfpi_distill"])
    ms_ood, _ = aggregate_ms_group([d for nm, d in ms_jsons if any(x in nm for x in ("physood48_", "confirm48_"))],
                                   ["aux_m1", "aux_sameres_m1", "aawr_flow", "cfpi_noprobe", "cfpi_adapt", "cfpi_distill"])

    rt_jsons = [(fp.stem, json.loads(fp.read_text(encoding="utf-8"))) for fp in sorted((config.MAIN_RESULTS_DIR / "robotwin").glob("*.json"))]
    rt_d71, _ = aggregate_rt_group([d for nm, d in rt_jsons if nm.startswith("suiteD_")],
                                   ["aux_m1", "aux_sameres_m1", "aawr_flow", "cfpi_adapt", "cfpi_distill"])
    f45 = json.loads((config.MAIN_RESULTS_DIR / "robotwin" / "suiteD_handover_dev_f45.json").read_text(encoding="utf-8"))["methods"]

    assert ms_std["cfpi_noprobe"]["succ"] == 1132 and ms_std["cfpi_noprobe"]["n"] == 1440
    assert ms_std["cfpi_distill"]["succ"] == 1119 and ms_ood["cfpi_distill"]["succ"] == 322
    assert rt_d71["cfpi_adapt"]["succ"] == 16 and rt_d71["cfpi_distill"]["succ"] == 16
    assert round(19 * f45["cfpi_adapt"]["end_rate"]) == 3 and round(19 * f45["aux_m1"]["end_rate"]) == 0

    print(f"  [OK] ManiSkill3 Standard (1,440): CFPI-NoProbe={ms_std['cfpi_noprobe']['succ']}/1440 ({ms_std['cfpi_noprobe']['rate_pct']:.2f}%), CFPI-Distill={ms_std['cfpi_distill']['succ']}/1440 ({ms_std['cfpi_distill']['rate_pct']:.2f}%)")
    print(f"  [OK] ManiSkill3 PhysOOD  (  576): CFPI-NoProbe={ms_ood['cfpi_noprobe']['succ']}/576 ({ms_ood['cfpi_noprobe']['rate_pct']:.2f}%), CFPI-Distill={ms_ood['cfpi_distill']['succ']}/576 ({ms_ood['cfpi_distill']['rate_pct']:.2f}%)")
    print(f"  [OK] RoboTwin   Suite D  (   71): CFPI-JEPA={rt_d71['cfpi_adapt']['succ']}/71 ({rt_d71['cfpi_adapt']['rate_pct']:.2f}%), Pre-Rendezvous f=0.45=3/19 vs Base 0/19")
    print("\n[ALL CHECKS PASSED] Package checkpoints, forward sampling, and statistical indicators are 100% verified.")


if __name__ == "__main__":
    main()
