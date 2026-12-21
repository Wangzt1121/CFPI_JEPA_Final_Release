"""Shared collection and deployment contract for matched DP3 interventions."""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import numpy as np

CHUNK = 4
MAX_STEPS = 50
N = 8
REPEAT = 8
HOLD = 9
HORIZONS = (1, 2, 4)
PERTURB_STEPS = (12, 13)
SCHEMA = "action_effect_online_v2"
CANDIDATE_VERSION = "dp3_base_and_3_ddim_plus_4_local_v1"
CONTINUATION = "frozen_dp3_replan4_crn_v1"
START_TOL = 2e-5


def can_plan(step, recovery):
    first = 16 if recovery else CHUNK
    return step >= first and step % CHUNK == 0 and step + CHUNK <= MAX_STEPS


def hold_command(previous):
    action = np.zeros((len(previous), CHUNK, 4), np.float32)
    action[..., 3] = previous[:, -1, 3, None]
    return action


def perturb(cmd, seeds, task):
    sign = np.where(np.asarray(seeds) % 2 == 0, 1, -1)
    cmd[:, 0], cmd[:, 1], cmd[:, 2] = .25 * sign, -.20 * sign, .12
    cmd[:, 3] = -1 if task == "push" else .5


def continuation_id(checkpoint_sha256):
    return f"{checkpoint_sha256}:{CONTINUATION}"


def continuation_round(step, replica=0):
    return step // CHUNK + 10000 * replica


def unique_chunks(candidates):
    """Keep the first occurrence of each command, always including the anchor."""
    valid = np.ones(candidates.shape[:2], dtype=bool)
    for k in range(1, candidates.shape[1]):
        valid[:, k] = ~np.all(candidates[:, k:k+1] == candidates[:, :k], axis=(-1, -2)).any(1)
    return valid
