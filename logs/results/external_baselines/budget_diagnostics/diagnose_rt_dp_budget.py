"""RoboTwin DP on the same held-out handover seed with a longer action budget and a native-physics control."""
import importlib
import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'envs/dp3-extra'))
import run_suite_g as rt

repo=ROOT/'repos/ICML-2026-EnsembleVLA-main'
sys.path.insert(0,str(repo))
shared=rt.load_adapter('xvla')
deploy=importlib.import_module('policy.DP.deploy_policy')
cwd=Path.cwd()
try:
    os.chdir(repo)
    model=deploy.get_model(dict(task_name='handover_block',expert_data_num=50,left_arm_dim=6,right_arm_dim=6,
                              ckpt_path=str(ROOT/'weights/dp_handover/base_dp.ckpt')))
finally:
    os.chdir(cwd)
shader=rt.sapien.render.set_camera_shader_dir
rt.sapien.render.set_camera_shader_dir=lambda *_: shader('default')
rt.sapien.render.set_ray_tracing_denoiser=lambda *a,**k: None
rt.sapien.render.set_ray_tracing_samples_per_pixel=lambda *a,**k: None
rt.sapien.render.set_ray_tracing_path_depth=lambda *a,**k: None
rt.torch.set_num_threads(2)

class Marker(rt.TimedScene):
    def __init__(self,env):
        super().__init__(env.scene,env.check_success,3720,16080)
        self.env=env
        self.scores={}
    def step(self,*a,**kw):
        super().step(*a,**kw)
        if self.tick in (3720,4020,8040,12060):
            row=dict(physics_ticks=self.tick,once=self.first_success is not None,at_tick=bool(self.success_check()),
                     action_count=self.env.take_action_cnt,first_success_tick=self.first_success)
            self.scores[self.tick]=row
            print(json.dumps(dict(stage='checkpoint',physics=self.env._diagnostic_physics,**row)),flush=True)


def rollout(modified):
    task='handover_block'
    seed,_,_,actor,_,mscale,instruction=rt.study_spec(task)
    cfg=shared.build_task_args(task,'demo_clean')
    cfg['camera']['head_camera_type']='L515'
    cfg['data_type'].update(depth=True,qpos=True,endpose=True,rgb=True)
    env=rt.helpers.class_decorator(task)
    env._diagnostic_physics='suite_g' if modified else 'native'
    saved_scene=saved_check=None
    try:
        env.setup_demo(now_ep_num=0,seed=seed,is_test=True,**cfg)
        env.set_instruction(instruction=instruction)
        obj=getattr(env,actor)
        pose=obj.get_pose()
        if modified:
            body=getattr(obj,'actor',obj).find_component_by_type(rt.physx.PhysxRigidDynamicComponent)
            body.mass=float(body.mass)*mscale
            body.inertia=np.asarray(body.inertia)*mscale
            for shape in body.get_collision_shapes():
                old=shape.physical_material
                shape.physical_material=rt.physx.PhysxMaterial(.20,.20,old.restitution)
        saved_scene,saved_check=env.scene,env.check_success
        marker=Marker(env)
        env.scene=marker
        env.check_success=lambda:False
        env.step_lim=120
        deploy.reset_model(model)
        rt.torch.manual_seed(seed)
        try:
            while env.take_action_cnt<120 and marker.first_success is None:
                if not model.runner.obs:
                    model.update_obs(deploy.encode_obs(env.get_obs()))
                actions=np.asarray(model.get_action())
                if actions.ndim!=2 or actions.shape[1]!=14 or not np.isfinite(actions).all():
                    raise ValueError(f'Invalid actions {actions.shape}')
                for action in actions:
                    if env.take_action_cnt>=120 or marker.first_success is not None:
                        break
                    env.take_action(action,action_type='qpos')
                    model.update_obs(deploy.encode_obs(env.get_obs()))
        except rt.HorizonReached:
            pass
        return dict(physics=env._diagnostic_physics,seed=seed,initial_pose=pose.p.tolist()+pose.q.tolist(),
                    physics_ticks=marker.tick,action_count=env.take_action_cnt,first_success_tick=marker.first_success,
                    snapshots=marker.scores,success_once=marker.first_success is not None,success_at_end=bool(saved_check()))
    finally:
        if saved_scene is not None:
            env.scene,env.check_success=saved_scene,saved_check
        env.close_env()

with (ROOT/'runs/rt_dp_budget_diagnostic.jsonl').open('w') as fd:
    for modified in (True,False):
        row=rollout(modified)
        print(json.dumps(row),file=fd,flush=True)
        print(json.dumps(row),flush=True)
