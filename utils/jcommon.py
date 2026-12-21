"""Isolated official-DP3 joint-generation experiment; historical assets are read-only."""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import sys,os,json,time,copy
from pathlib import Path
import numpy as np
import torch
ROOT=_pkg_cfg.PACKAGE_ROOT
BASECODE=ROOT/'src/dp3_baseline'
sys.path.insert(0,str(BASECODE))
from common import TASKS,save,npv,make_env,observe,execute,agent_state
from policy import load_policy,make_policy
BASE_DATA=ROOT/'data/processed/dp3_unified_20261106'
DATA=Path(os.environ.get('JEPA_DP3_JOINT_DATA',str(ROOT/'data/processed/dp3_joint_20261106')))
pass
OUT=Path(os.environ.get('JEPA_DP3_JOINT_OUT',str(ROOT/'outputs/dp3_joint_20261106')))
pass
CODE=Path(__file__).resolve().parent

def task_data(task):
    contract=DATA/'task_overrides.json'
    mapping=json.loads(contract.read_text()) if contract.exists() else {}
    target=Path(mapping[task]) if task in mapping else DATA/task
    pass
    return target

def base_checkpoint(task):return ROOT/'outputs/dp3_baseline_20261106'/task/'dp3_expert/best.pt'
def tx(x,device='cuda'):return torch.as_tensor(x,dtype=torch.float32,device=device)
def tree_cpu(x):return {k:tree_cpu(v) for k,v in x.items()} if isinstance(x,dict) else x.detach().cpu().clone()
def select(x,i):return {k:select(v,i) for k,v in x.items()} if isinstance(x,dict) else x[i:i+1].detach().cpu().clone()
def repeat_tree(xs,device,n):
    return {k:repeat_tree([x[k] for x in xs],device,n) for k in xs[0]} if isinstance(xs[0],dict) else torch.cat([x.to(device).repeat_interleave(n,0) for x in xs])
def restore(base,snapshots,n):
    base.set_state_dict(repeat_tree([s['state'] for s in snapshots],base.device,n))
    base.agent.controller.reset()
    base.agent.controller.set_state(repeat_tree([s['controller'] for s in snapshots],base.device,n))
    if hasattr(base,'_elapsed_steps'):
        base._elapsed_steps[:]=torch.as_tensor(np.repeat([s['elapsed'] for s in snapshots],n),device=base.device)

def policy_obs(pc,prop,goal,previous):
    goals=np.repeat(goal[:,None],2,1) if goal.ndim==2 else goal
    return {'point_cloud':tx(pc[...,:3]),'agent_pos':tx(agent_state(prop,goals,previous))}

def noise(seeds,round_id):
    return torch.stack([torch.randn(16,4,generator=torch.Generator().manual_seed(991000+int(s)*53+round_id*997)) for s in seeds]).cuda()

@torch.no_grad()
def clean_sample(policy,obs,eps):
    n=policy.normalizer.normalize(obs);B=len(eps)
    features=policy.obs_encoder({k:v.reshape(-1,*v.shape[2:]) for k,v in n.items()}).reshape(B,-1)
    x=eps.clone();sch=policy.noise_scheduler;sch.set_timesteps(10,device=x.device)
    for t in sch.timesteps:x=sch.step(policy.model(x,t,global_cond=features),t,x,eta=0.).prev_sample
    return policy.normalizer['action'].unnormalize(x).clamp(-1,1)

def object_position(base,task):return npv((base.cubeA if task=='stack' else base.cube if task=='pick' else base.obj).pose.p).copy()
def physical_goal(base,task):
    return npv(base.cubeB.pose.p).copy()+[0,0,.04] if task=='stack' else npv(base.goal_site.pose.p).copy() if task=='pick' else npv(base.goal_region.pose.p).copy()

def contact(base,task):
    obj=base.cubeA if task=='stack' else base.cube if task=='pick' else base.obj
    links=[l for l in base.agent.robot.links if l.name in ['panda_hand','panda_leftfinger','panda_rightfinger']]
    return np.stack([npv(torch.linalg.norm(base.scene.get_pairwise_contact_impulses(obj,l),dim=-1)) for l in links],-1)

def frozen(model):model.eval();model.requires_grad_(False);return model
