"""Run the RDT authors' published RGB Diffusion Policy on CFPI ManiSkill reset scenes."""
import argparse
import ast
import json
import sys
from pathlib import Path

import gymnasium as gym
import hydra
import dill
import numpy as np
import torch
import sapien.physx as physx
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
CFPI = ROOT.parent / 'CFPI_JEPA_Final_Release'
UPSTREAM = ROOT / 'repos' / 'RoboticsDiffusionTransformer-main'
sys.path.insert(0, str(ROOT / 'envs' / 'ms-dp-fork'))
sys.path.insert(0, str(CFPI))
import config as project_config
import generate  # register the exact CFPI PickCube variant

CASES = {
    'reserved48': (('pick', 'native', 5913000), ('stack', 'native', 5914000)),
    'physood48': (('pick', 'light_slip', 8800000), ('stack', 'heavy_slip', 8800000)),
    'confirm48': (('pick', 'feather_slip', 9900000), ('stack', 'ultra_heavy_slip', 9900000)),
}
TASK_IDS = {'pick':'PickCube-v1', 'stack':'StackCube-v1'}


def upstream_literal(path, name):
    parsed = ast.parse(path.read_text())
    for entry in parsed.body:
        if isinstance(entry, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in entry.targets):
            return ast.literal_eval(entry.value)
    raise ValueError(name)


def load_baseline():
    if not OmegaConf.has_resolver('eval'):
        OmegaConf.register_new_resolver('eval', eval)
    with (ROOT / 'weights/maniskill_comparators/700.ckpt').open('rb') as fd:
        checkpoint = torch.load(fd, map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = checkpoint['cfg']
    model = hydra.utils.instantiate(cfg.policy)
    key = 'ema_model' if cfg.training.use_ema else 'model'
    model.load_state_dict(checkpoint['state_dicts'][key], strict=True)
    print(f'Loaded published {key} with {model.num_inference_steps} denoising steps', flush=True)
    return model.eval().requires_grad_(False).to('cuda')


def scene(task, seeds, material, upstream, ticks):
    args = dict(num_envs=len(seeds), obs_mode='rgb', sim_backend='physx_cuda',
                control_mode='pd_joint_pos', render_mode='rgb_array', max_episode_steps=ticks)
    if upstream:
        env = gym.make(TASK_IDS[task], **args)
    elif task == 'pick':
        env = gym.make('S16PickCube-v0', physical_conditions=[(.5,1.)], branches_per_condition=len(seeds), **args)
    else:
        env = gym.make('StackCube-v1', robot_uids='panda_wristcam', **args)
    base = env.unwrapped
    if material == 'native':
        obs, _ = env.reset(seed=seeds)
    else:
        values = upstream_literal(CFPI / 'train/eval_ms_cfpi_jepa.py', 'MS_EVAL_MATERIALS')
        scale, mu = values[material]
        original = base._load_scene
        def load(options):
            original(options)
            actor = base.cube if task == 'pick' else base.cubeA
            for obj in actor._objs:
                rigid = obj.find_component_by_type(physx.PhysxRigidDynamicComponent)
                if rigid is not None:
                    rigid.mass = float(rigid.mass) * scale
                    rigid.inertia = np.asarray(rigid.inertia) * scale
                    for shape in rigid.get_collision_shapes():
                        old = shape.physical_material
                        shape.physical_material = physx.PhysxMaterial(mu, mu, old.restitution)
            for link in base.agent.robot.get_links():
                if 'finger' in link.name:
                    for obj in link._objs:
                        for shape in obj.get_collision_shapes():
                            old = shape.physical_material
                            shape.physical_material = physx.PhysxMaterial(mu, mu, old.restitution)
        base._load_scene = load
        try:
            env.reset(seed=seeds, options={'reconfigure': True})
        finally:
            base._load_scene = original
        obs, _ = env.reset(seed=seeds)  # matches the original evaluator immediately before each rollout
    return env, obs


@torch.inference_mode()
def rollout(policy, case, task, material, seeds, horizon, upstream):
    env, obs = scene(task, seeds, material, upstream, horizon)
    base = env.unwrapped
    actor = base.cube if task == 'pick' else base.cubeA
    pose = actor.pose.raw_pose.cpu().tolist()
    once = np.zeros(len(seeds), dtype=bool)
    success = None
    try:
        for t in range(horizon):
            if t % 8 == 0:  # native published execution schedule
                rgb = env.render().to('cuda').float().permute(0, 3, 1, 2)
                proprio = obs['agent']['qpos'].to('cuda')
                norm_state = (proprio - STATE_MIN) / (STATE_MAX - STATE_MIN) * 2 - 1
                action = policy.predict_action({'agent_pos': norm_state, 'head_cam': rgb})['action_pred']
                action = (action + 1) / 2 * (ACTION_MAX - ACTION_MIN) + ACTION_MIN
                if action.shape[0] != len(seeds) or action.shape[-1] != 8 or not torch.isfinite(action).all():
                    raise ValueError(f'Invalid action {action.shape}')
            obs, _, _, _, info = env.step(action[:, t % 8, :])
            success = info['success'].detach().cpu().numpy().reshape(-1)
            once |= success
        return [dict(task=task, suite=case, condition='normal', material=material,
                     source_scene='upstream' if upstream else 'cfpi', control_mode='pd_joint_pos',
                     seed=seed, initial_pose=p, horizon=horizon, success_at_end=bool(end), success_once=bool(anytime))
                for seed,p,end,anytime in zip(seeds,pose,success,once,strict=True)]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', nargs='+', choices=('upstream', *CASES), required=True)
    parser.add_argument('--tasks', nargs='+', choices=('pick', 'stack'), default=('pick', 'stack'))
    parser.add_argument('--limit', type=int, default=48)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    global STATE_MIN, STATE_MAX, ACTION_MIN, ACTION_MAX
    stats = upstream_literal(UPSTREAM / 'eval_sim/eval_dp.py', 'DATA_STAT')
    STATE_MIN, STATE_MAX, ACTION_MIN, ACTION_MAX = (
        torch.as_tensor(stats[key], device='cuda') for key in ('state_min','state_max','action_min','action_max'))
    torch.manual_seed(20261220)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    policy = load_baseline()
    with args.out.open('a', encoding='utf-8') as fd:
        for case in args.suite:
            is_upstream = case == 'upstream'
            jobs = ((task, 'native', 20241201) for task in args.tasks) if is_upstream else CASES[case]
            for task,material,start in jobs:
                if task not in args.tasks:
                    continue
                for k in range(0, args.limit, args.batch_size):
                    seeds = list(range(start+k, start+min(k+args.batch_size,args.limit)))
                    rows = rollout(policy,case,task,material,seeds,400 if is_upstream else 50,is_upstream)
                    for row in rows:
                        line = json.dumps(row, ensure_ascii=False)
                        print(line, flush=True)
                        fd.write(line+'\n')
                    fd.flush()

if __name__ == '__main__':
    main()

