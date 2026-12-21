"""Unified Cross-Platform Configuration & Module Path Registry for CFPI-JEPA & CFPI-Distill."""
import os
from pathlib import Path
import sys

PACKAGE_ROOT = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_ROOT / "data"
MODELS_DIR = PACKAGE_ROOT / "models"
MS_CKPT_DIR = MODELS_DIR / "maniskill3"
RT_CKPT_DIR = MODELS_DIR / "robotwin"

LOGS_DIR = PACKAGE_ROOT / "logs"
HISTORY_DIR = LOGS_DIR / "training_history"
RESULTS_DIR = LOGS_DIR / "results"
MAIN_RESULTS_DIR = RESULTS_DIR / "main"
ABLATION_RESULTS_DIR = RESULTS_DIR / "ablation"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
DOCS_DIR = RESULTS_DIR / "docs"

EXTERNAL_RAW_DATA_DIR = Path(os.environ.get("CFPI_EXTERNAL_RAW_DATA", str(DATA_DIR / "external_raw")))

# Locked Experimental Hyperparameters (matching reported benchmarks)
MS_HORIZON = 12
RT_HORIZON = 16
CANDIDATE_MODES = ((2, 1), (2, 0), (3, 0), (4, 0))
MS_TCD_SCALE = 0.14
RT_TCD_SCALE = 0.07
ALIGN_HARD_VETO = 0.22
PROBE_NET_VOI_MIN = 0.015
DROP_CLOCK_REANCHOR = 0.35


def ensure_package_paths() -> None:
    for sub in (PACKAGE_ROOT, MODELS_DIR, PACKAGE_ROOT / "train", PACKAGE_ROOT / "utils"):
        s = str(sub)
        if s not in sys.path:
            sys.path.insert(0, s)


ensure_package_paths()
