"""Paths and legal ManiSkill observation contract for all baseline variants."""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import json, os, sys
from pathlib import Path
import numpy as np
import torch

ROOT=_pkg_cfg.PACKAGE_ROOT
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'envs/dp3_vendor'),str(HERE/'vendor')]
DATA=ROOT/'data/processed/dp3_unified_20261106'
OUT=ROOT/'outputs/dp3_baseline_20261106'
TASKS={'pick':'PickCube-v1','push':'PushCube-v1','stack':'StackCube-v1'}
CONDITIONS=[(.03,.5),(.25,1.),(.70,2.),(1.40,.7),(.50,1.5),(2.,3.)]

def save(path,obj):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def npv(x):return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

def stack_states(groups,t,device):
    import h5py
    return {k:stack_states([g[k] for g in groups],t,device) if isinstance(v,h5py.Group)
            else torch.as_tensor(np.concatenate([g[k][min(t,len(g[k])-1):min(t,len(g[k])-1)+1] for g in groups]),device=device)
            for k,v in groups[0].items()}

def make_env(task,n,condition=None,max_steps=50,*,render_backend=None,sensor_configs=None):
    import gymnasium as gym
    pass
    import generate
    render_options = {} if render_backend is None else {'render_backend': render_backend}
    if sensor_configs is not None:
        render_options["sensor_configs"] = sensor_configs
    if task=='stack':
        import mani_skill.envs
        # Official StackCube is retained: no altered success predicate.
        return gym.make('StackCube-v1',num_envs=n,robot_uids='panda_wristcam',obs_mode='pointcloud',
            sim_backend='physx_cuda',control_mode='pd_ee_delta_pos',render_mode='rgb_array',
            max_episode_steps=max_steps,**render_options)
    return gym.make('S16PickCube-v0' if task=='pick' else 'S16PushCube-v0',num_envs=n,
        physical_conditions=[(.5,1.) if condition is None else CONDITIONS[condition]],
        branches_per_condition=n,obs_mode='pointcloud',sim_backend='physx_cuda',
        control_mode='pd_ee_delta_pos',render_mode='rgb_array',max_episode_steps=max_steps,**render_options)

def cloud(obs,n=512):
    """World RGB-D points, fixed crop and visible color cues; never actor segmentation."""
    points=npv(obs['pointcloud']['xyzw']);colors=npv(obs['pointcloud']['rgb']);result=[]
    for xyz,rgb in zip(points,colors):
        valid=(xyz[:,3]>0)&np.isfinite(xyz).all(-1)
        crop=valid&(xyz[:,0]>-.35)&(xyz[:,0]<.5)&(abs(xyz[:,1])<.35)&(xyz[:,2]>.012)&(xyz[:,2]<.45)
        ids=np.flatnonzero(crop)
        if not len(ids):ids=np.flatnonzero(valid)
        if not len(ids):raise RuntimeError('No valid RGB-D points')
        # Sample each visible colored object fairly; StackCube also has a green cube.
        c=rgb.astype(np.float32)
        cues=[np.flatnonzero(crop&(c[:,j]>65)&(c[:,j]>1.25*c[:,(j+1)%3])&(c[:,j]>1.25*c[:,(j+2)%3])) for j in range(3)]
        cues=[x for x in cues if len(x)]
        take=lambda x,k:x[np.linspace(0,len(x)-1,k).astype(int)]
        quota=n//(2*len(cues)) if cues else 0
        # Keep the sampling rule identical while remaining valid on Python 3.10.
        # Starred expressions inside a NumPy index are not accepted by that runtime.
        chosen_parts=[take(x,quota) for x in cues]
        chosen_parts.append(take(ids,n-quota*len(cues)))
        chosen=np.concatenate(chosen_parts).astype(int)
        result.append(np.c_[xyz[chosen,:3],c[chosen]/255.])
    return np.asarray(result,np.float32)

def stack_observed_goal(pc):
    """Estimate the stacking target from publicly visible green geometry."""
    xyz = pc[..., :3]
    rgb = pc[..., 3:]
    green = (rgb[..., 1] > 1.25 * rgb[..., 0]) & (rgb[..., 1] > 1.25 * rgb[..., 2]) & (rgb[..., 1] > .25)
    count = green.sum(-1)
    goal = (xyz * green[..., None]).sum(1) / np.maximum(count[:, None], 1)
    goal[:, 2] += .04
    goal[count == 0] = [0., 0., .06]
    return goal.astype(np.float32)


def observe(base,task):
    obs=base.get_obs();pc=cloud(obs)
    prop=np.c_[npv(obs['agent']['qpos']),npv(obs['agent']['qvel']),npv(obs['extra']['tcp_pose'])].astype(np.float32)
    assert prop.shape[-1]==25
    if task=='pick':goal=npv(obs['extra']['goal_pos']).astype(np.float32)
    elif task=='push':
        # Public commanded target, supplied identically to all models.
        goal=npv(base.goal_region.pose.p).astype(np.float32)
    else:
        goal=stack_observed_goal(pc)
    return pc,prop,goal

def execute(base,actions):
    """Exactly the controller's normalized four-dimensional action contract."""
    actions=np.clip(np.asarray(actions,np.float32),-1.,1.)
    previous=base._obs_mode;base._obs_mode='none'
    try:_,_,_,_,info=base.step(torch.as_tensor(actions,device=base.device))
    finally:base._obs_mode=previous
    return info,actions

def agent_state(prop,goal,previous):return np.concatenate([prop,goal,previous],-1).astype(np.float32)
