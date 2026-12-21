"""Shared ManiSkill recovery full-takeover (RFT) & normal closed-loop protocol.

Supports two standard evaluation conditions on official StackCube-v1 / PickCube-v1:
1. Normal (steps 0..49): evaluated policy controls from reset to step 50.
2. Perturbed Recovery (steps 16..49): frozen official DP3 runs steps 0..15 with fixed
   perturbation at steps 12/13 (identical to robot_phase4 matched-recovery data), then
   evaluated policy controls every step from 16 to 50.
3. Hard / Occluded Recovery: double perturbation (12, 13, 14) or partial view occlusion
   to test world-model robustness under OOD dynamics and occlusion.

Only public observations (512-point XYZRGB cloud, 25-d proprio, visible goal, previous
action) are ever passed to policies. Privileged simulator state is supervision-only.
"""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import os, sys
from pathlib import Path
import numpy as np
import torch

ROOT = _pkg_cfg.PACKAGE_ROOT
for p in (ROOT/'envs/dp3_vendor', ROOT/'src/dp3_baseline', ROOT/'src/dp3_joint',
          ROOT/'src/action_effect_prefix_pick_stage6_20261119'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from jcommon import (base_checkpoint, clean_sample, frozen, load_policy, make_env, noise, npv,
                     object_position, physical_goal, policy_obs, repeat_tree, tree_cpu, contact)  # noqa
from common import observe, execute  # noqa
from online_protocol import CHUNK, MAX_STEPS, continuation_round, perturb  # noqa

TAKEOVER = 16
HIST_LEN = 4
RESERVED = {'pick': (5913000, 5913047), 'stack': (5914000, 5914047)}


def assert_not_reserved(task, seeds):
    lo, hi = RESERVED[task]
    bad = [s for s in seeds if lo <= s <= hi]
    assert not bad, f'reserved evaluation seeds used: {bad[:4]}'


def actor_of(b, task):
    return b.cube if task == 'pick' else b.cubeA


def teacher_v2(b, task):
    """Privileged geometric teacher (training supervision only)."""
    obj = object_position(b, task)
    goal = np.asarray(physical_goal(b, task))
    tcp = npv(b.agent.tcp.pose.p)
    actor = actor_of(b, task)
    grasp = npv(b.agent.is_grasping(actor)).reshape(-1)
    xy_error = np.linalg.norm(tcp[:, :2] - obj[:, :2], axis=1)
    above = obj.copy()
    above[:, 2] += np.where(xy_error > .022, .063, .002)
    at_grasp = (xy_error < .024) & (np.abs(tcp[:, 2] - obj[:, 2]) < .027)
    destination = goal.copy()
    if task == 'stack':
        destination[:, 2] += np.where(np.linalg.norm(obj[:, :2] - goal[:, :2], axis=1) > .025, .075, .001)
    target = np.where(grasp[:, None], tcp + destination - obj, above)
    near = np.linalg.norm(obj - goal, axis=1)
    release = (task == 'stack') & grasp & (near < .013)
    grip = np.where((grasp | at_grasp) & ~release, -1., 1.)
    xyz = np.clip((target - tcp) / .075, -1, 1)
    if task == 'stack':
        placed = (~grasp) & (near < .02)
        xyz = np.where(placed[:, None], np.array([[0., 0., .6]]), xyz)
        grip = np.where(placed, 1., grip)
    return np.column_stack((xyz, grip)).astype(np.float32)


def privileged(b, task):
    actor = actor_of(b, task)
    return dict(obj_pos=object_position(b, task).astype(np.float32),
                obj_quat=npv(actor.pose.q).astype(np.float32),
                goal_pos=np.asarray(physical_goal(b, task), np.float32),
                tcp=npv(b.agent.tcp.pose.p).astype(np.float32),
                grasp=npv(b.agent.is_grasping(actor)).reshape(-1).astype(bool))


class History:
    """Multi-frame public observation history (T_o = HIST_LEN frames)."""

    def __init__(self, pc, prop, goal, length=HIST_LEN):
        self.length = length
        self.pc = np.repeat(pc[:, None], length, 1)
        self.prop = np.repeat(prop[:, None], length, 1)
        self.goal = np.repeat(goal[:, None], length, 1)
        self.prev = np.zeros((len(pc), length, 4), np.float32)

    def push(self, pc, prop, goal, actual):
        self.pc = np.concatenate((self.pc[:, 1:], pc[:, None]), 1)
        self.prop = np.concatenate((self.prop[:, 1:], prop[:, None]), 1)
        self.goal = np.concatenate((self.goal[:, 1:], goal[:, None]), 1)
        self.prev = np.concatenate((self.prev[:, 1:], actual[:, None]), 1)

    def copy(self):
        h = History.__new__(History)
        h.length = self.length
        h.pc, h.prop, h.goal, h.prev = (v.copy() for v in (self.pc, self.prop, self.goal, self.prev))
        return h

    def obs(self):
        return dict(pc=self.pc.astype(np.float32), prop=self.prop.astype(np.float32),
                    goal=self.goal.astype(np.float32), prev=self.prev.astype(np.float32))


def load_dp3(task):
    return frozen(load_policy(base_checkpoint(task))[0])


@torch.no_grad()
def dp3_chunk(dp, hist, seeds, t):
    eps = noise(seeds, continuation_round(t))
    return npv(clean_sample(dp, policy_obs(hist.pc[:, -2:], hist.prop[:, -2:],
                                           hist.goal[:, -1], hist.prev[:, -2:]), eps))[:, 1:5]


def perturb_hard(cmd, seeds, task):
    """Stronger perturbation (1.5x lateral impulse + gripper slip) for hard OOD recovery."""
    sign = np.where(np.asarray(seeds) % 2 == 0, 1, -1)
    cmd[:, 0], cmd[:, 1], cmd[:, 2] = .38 * sign, -.30 * sign, .18
    cmd[:, 3] = -1 if task == 'push' else .75


@torch.no_grad()
def run_prefix(task, seeds, dp, *, perturb_fn=perturb, perturb_steps=(12, 13)):
    env = make_env(task, len(seeds))
    env.reset(seed=list(map(int, seeds)))
    b = env.unwrapped
    pc, prop, goal = observe(b, task)
    hist = History(pc, prop, goal)
    proposal = None
    for t in range(0, TAKEOVER):
        if t % CHUNK == 0:
            proposal = dp3_chunk(dp, hist, seeds, t)
        cmd = proposal[:, t % CHUNK].copy()
        if t in perturb_steps:
            perturb_fn(cmd, seeds, task)
        _, actual = execute(b, cmd)
        pc, prop, goal = observe(b, task)
        hist.push(pc, prop, goal, actual)
    saved = (tree_cpu(b.get_state_dict()), tree_cpu(b.agent.controller.get_state()))
    return env, saved, hist


def restore(b, saved, step):
    sim, controller = saved
    b.set_state_dict(repeat_tree([sim], b.device, 1))
    b.agent.controller.reset()
    b.agent.controller.set_state(repeat_tree([controller], b.device, 1))
    b._elapsed_steps[:] = step
