"""Evaluate EnsembleVLA's public RGB Diffusion Policy on CFPI Suite G handover."""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'envs/dp3-extra'))
import run_suite_g as suite_g


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit', type=int, default=20, choices=range(1,21))
    p.add_argument("--start", type=int, default=0, choices=range(20))
    p.add_argument("--part", default="")
    opts = p.parse_args()
    repo = ROOT / 'repos/ICML-2026-EnsembleVLA-main'
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    deploy = importlib.import_module('policy.DP.deploy_policy')
    shared = suite_g.load_adapter('xvla')
    runtime_cwd = Path.cwd()
    os.chdir(repo)
    model = deploy.get_model(dict(task_name='handover_block', expert_data_num=50,
                                 left_arm_dim=6, right_arm_dim=6,
                                 ckpt_path=str(ROOT / 'weights/dp_handover/base_dp.ckpt')))
    os.chdir(runtime_cwd)

    class Policy:
        @property
        def instruction(self):
            return ''

        @instruction.setter
        def instruction(self, value):
            deploy.reset_model(model)

    def chunk(env, _policy, _trace, **_kwargs):
        if not model.runner.obs:
            model.update_obs(deploy.encode_obs(env.get_obs()))
        actions = np.asarray(model.get_action())
        if actions.ndim != 2 or actions.shape[1] != 14 or not np.isfinite(actions).all():
            raise ValueError(f'Invalid joint action shape {actions.shape}')
        for action in actions:
            env.take_action(action, action_type='qpos')
            model.update_obs(deploy.encode_obs(env.get_obs()))

    shader = suite_g.sapien.render.set_camera_shader_dir
    suite_g.sapien.render.set_camera_shader_dir = lambda *_: shader('default')
    suite_g.sapien.render.set_ray_tracing_denoiser = lambda *a, **k: None
    suite_g.sapien.render.set_ray_tracing_samples_per_pixel = lambda *a, **k: None
    suite_g.sapien.render.set_ray_tracing_path_depth = lambda *a, **k: None
    suite_g.torch.set_num_threads(2)
    def build_task_args(*args, **kwargs):
        cfg = shared.build_task_args(*args, **kwargs)
        cfg["camera"]["head_camera_type"] = "L515"  # published checkpoint camera (320 x 180)
        return cfg

    adapter = SimpleNamespace(build_task_args=build_task_args, _run_xvla_chunk=chunk)
    dest = ROOT / "runs/suite_g/dp" / (f"results_{opts.part}.jsonl" if opts.part else "results.jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if dest.is_file():
        for line in dest.read_text().splitlines():
            row = json.loads(line)
            if row['status'] == 'complete':
                done.add(row['episode_index'])
    with dest.open('a', encoding='utf-8') as fd:
        for i in range(opts.start, opts.limit):
            if i in done:
                continue
            row = dict(method='dp', **suite_g.run_one(adapter, Policy(), 'handover_block', i))
            line = json.dumps(row, ensure_ascii=False)
            print(line, flush=True)
            print(line, file=fd, flush=True)
            if row['status'] != 'complete':
                raise SystemExit(2)

if __name__ == '__main__':
    main()
