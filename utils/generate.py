"""Real short branches; substep contacts; source-grouped splits. No global edits."""
from __future__ import annotations
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse,copy,json,sys,time
from pathlib import Path
import gymnasium as gym
import h5py,numpy as np,torch
import sapien.physx as physx
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.registration import register_env
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
pass
from generate_branches import ContactPushCube,CONDITIONS,npv,state_at,proprio

class ContactRecorder:
    recording=False
    def _after_simulation_step(self):
        super()._after_simulation_step()
        if self.recording:
            values=[torch.linalg.norm(self.scene.get_pairwise_contact_impulses(self.obj,l),dim=-1)
                    for l in self.contact_links]
            self.substep_impulses.append(torch.stack(values,-1).clone())

@register_env('S16PushCube-v0',max_episode_steps=200)
class Push(ContactRecorder,ContactPushCube):pass

@register_env('S16PickCube-v0',max_episode_steps=200)
class Pick(ContactRecorder,PickCubeEnv):
    def __init__(self,*args,physical_conditions=None,branches_per_condition=18,**kwargs):
        self.s1_conditions=physical_conditions or CONDITIONS;self.s1_branches=branches_per_condition
        super().__init__(*args,**kwargs)
    @property
    def _default_sensor_configs(self):
        return super()._default_sensor_configs+[CameraConfig('side_camera',
            pose=sapien_utils.look_at(eye=[-.25,.4,.5],target=[.05,0,.08]),
            width=128,height=128,fov=np.pi/2,near=.01,far=100)]
    def _load_scene(self,options):
        super()._load_scene(options)
        self.obj=self.cube;self.s1_material_readback=[]
        for i,b in enumerate(self.obj._bodies):
            mu,scale=self.s1_conditions[i//self.s1_branches];before=float(b.mass)
            b.mass=before*scale;b.inertia=np.asarray(b.inertia)*scale
            m=physx.PhysxMaterial(mu,mu,0.)
            for shape in b.get_collision_shapes():shape.set_physical_material(m)
            self.s1_material_readback.append(dict(friction=float(mu),mass=float(b.mass),mass_scale=scale))

def cloud(obs,n=512):
    """Fixed RGB-D crop and visible red/blue object color cue; no actor IDs."""
    xyz=npv(obs['pointcloud']['xyzw']);rgb=npv(obs['pointcloud']['rgb']);result=[];counts=[]
    for x,c in zip(xyz,rgb):
        valid=(x[:,3]>0)&np.isfinite(x).all(-1)
        work=valid&(x[:,0]>-.35)&(x[:,0]<.5)&(abs(x[:,1])<.35)&(x[:,2]>.012)&(x[:,2]<.45)
        red=(c[:,0]>1.25*c[:,1])&(c[:,0]>1.25*c[:,2])&(c[:,0]>65)
        blue=(c[:,2]>1.25*c[:,0])&(c[:,2]>1.25*c[:,1])&(c[:,2]>65)
        cue=work&(red|blue);ids=np.flatnonzero(work);obj=np.flatnonzero(cue)
        if not len(ids):ids=np.flatnonzero(valid)
        take=lambda a,m:a[np.linspace(0,len(a)-1,m).astype(int)]
        sel=np.r_[take(obj,n//2),take(ids,n-n//2)] if len(obj) else take(ids,n)
        col=c[sel].astype('float32')/255
        # Fixed color canonicalisation reuses S1's visible-blue encoder on PickCube.
        # It is based only on observed RGB, identically at train and deployment.
        rr=red[sel];col[rr]=col[rr][:,[2,1,0]]
        result.append(np.c_[x[sel,:3],col]);counts.append(len(obj))
    return np.asarray(result,dtype='float32'),np.asarray(counts,dtype='int32')

def step(base,a,record=True):
    base.substep_impulses=[];base.recording=record;saved=base._obs_mode;base._obs_mode='none'
    try:_,_,_,_,info=base.step(torch.as_tensor(a,device=base.device,dtype=torch.float32))
    finally:base._obs_mode=saved;base.recording=False
    impulses=torch.stack(base.substep_impulses,1) if record else None
    return info,impulses

def clone_state(s):return {k:clone_state(v) if isinstance(v,dict) else v.clone() for k,v in s.items()}
def canonical(s):return {k:canonical(v) if isinstance(v,dict) else v[0:1].expand_as(v).clone() for k,v in s.items()}
def cube_state(base):return npv(base.get_state_dict()['actors']['cube']).copy()

def actions_for(task,h=6):
    a=[];names=[]
    if task=='push':
        for vx in [.02,.06,.10,.14,.18]:
            for vy in [-.06,0.,.06]:
                v=np.tile([vx,vy,0.,-1.],(h,1));a.append(v);names.append(f'push_x{vx:.2f}_y{vy:.2f}')
        for name,vec in [('pause',[0,0,0,-1]),('reverse',[-.08,0,0,-1]),('lift',[0,0,.12,-1])]:
            a.append(np.tile(vec,(h,1)));names.append(name)
    else:
        for dx in [-.060,-.030,0.,.030,.060]:
            for grip in [-.5,-1.]:
                v=np.zeros((h,4));v[:,3]=grip;v[:2,3]=1.
                v[:2,0]=dx/.1;v[3:,2]=.40
                a.append(v);names.append(f'grasp_x{dx:.3f}_g{grip}')
        for dy in [-.060,-.030,.030,.060]:
            v=np.zeros((h,4));v[:,3]=-1;v[:2,3]=1.;v[:2,1]=dy/.1;v[3:,2]=.40
            a.append(v);names.append(f'grasp_y{dy:.3f}')
        for name,grip,lift in [('open_hold',1.,0),('open_lift',1.,.40),('close_hold',-1.,0),('soft_close_lift',-.2,.40)]:
            v=np.zeros((h,4));v[:,3]=grip;v[3:,2]=lift;a.append(v);names.append(name)
    return np.asarray(a,dtype='float32'),names

def save_json(p,x):p.write_text(json.dumps(x,indent=2),encoding='utf-8')

def generate(task,out,nscene,points=512,pilot=False):
    start=time.time();out.mkdir(parents=True,exist_ok=False)
    root=Path('.');C=6;H=6
    raw,names=actions_for(task,H);a=np.clip(raw,-1,1);K=len(a);B=C*K
    if task=='push':
        design=json.loads((root/'data/processed/s1_contact_v1/design.json').read_text())
        chosen=design['roots'][::3]
        # Keep original 32/8/8 trajectory assignment, including pilot subsets.
        if pilot:chosen=[chosen[0],chosen[32],chosen[40]]
        else:chosen=chosen[:nscene]
        metas=[dict(trajectory=m['trajectory'],step=m['step']+offset,
                    stage=stage,split=m['split']) for m in chosen for offset,stage in [(1,'pre'),(2,'onset')]]
        source=root/'data/raw/demos/PushCube-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5'
    else:
        ns=nscene;nt=int(ns*2/3);nv=(ns-nt)//2
        metas=[dict(trajectory=f'pick_seed{19600+i}',seed=19600+i,stage=stage,
            split='train' if i<nt else 'val' if i<nt+nv else 'test') for i in range(ns) for stage in ['pre_close','partial_close']]
        source=None
    R=len(metas)
    env=gym.make('S16PushCube-v0' if task=='push' else 'S16PickCube-v0',num_envs=B,
        physical_conditions=CONDITIONS,branches_per_condition=K,obs_mode='pointcloud',
        sim_backend='physx_cuda',control_mode='pd_ee_delta_pos',render_mode='rgb_array')
    env.reset(seed=0);base=env.unwrapped
    base.contact_links=[l for l in base.agent.robot.links if l.name in ['panda_hand','panda_leftfinger','panda_rightfinger']]
    assert len(base.contact_links)==3
    save_json(out/'physics_readback.json',base.s1_material_readback)
    save_json(out/'design.json',dict(task=task,roots=metas,conditions=CONDITIONS,actions=names,
        horizon=H,points=points,source=str(source),control_mode='pd_ee_delta_pos',control_hz=20,
        position_scale_m=.1,fit_conditions=[0,1,2,3],ood_conditions=[4,5],
        contact='pairwise impulses per physics substep, hand and two fingers, threshold 1e-5 N.s',
        color_preprocess='visible red pixels swap R/B, fixed observable rule; S1 blue PointNet reused',
        privileged_inputs=False))
    original=h5py.File(source) if source else None
    saved_seed=None;pick_states={}
    with h5py.File(out/'branches.h5','w') as f:
        def ds(name,shape,dtype='float32'):
            return f.create_dataset(name,shape=shape,dtype=dtype,compression='gzip',compression_opts=1)
        D={name:ds(name,shape,dtype) for name,shape,dtype in [
            ('history_pointcloud',(R,C,2,points,6),'float32'),('history_proprio',(R,C,2,25),'float32'),
            ('future_pointcloud',(R,C,K,points,6),'float32'),('future_proprio',(R,C,K,25),'float32'),
            ('actions',(R,K,H,4),'float32'),('policy_raw_actions',(R,K,H,4),'float32'),
            ('action_was_clipped',(R,K,H,4),'bool'),('cube_states',(R,C,K,H+1,13),'float32'),
            ('tcp_positions',(R,C,K,H+1,3),'float32'),('contact_max',(R,C,K,H,3),'float32'),
            ('contact_sum',(R,C,K,H,3),'float32'),('contact_fraction',(R,C,K,H),'float32'),
            ('contact_initial',(R,C,3),'float32'),('success',(R,C,K,H),'bool'),
            ('grasped',(R,C,K,H),'bool'),('visible_pixels',(R,C,K),'int32'),
            ('initial_branch_state_max_error',(R,),'float32')]}
        for ri,m in enumerate(metas):
            if task=='push':
                state=state_at(original[m['trajectory']]['env_states'],m['step'],B,base.device)
                # Source pose is kept, while extreme inherited cube velocity is removed.
                state['actors']['cube'][:,7:]=0
                base.set_state_dict(state)
                base.agent.controller.reset()
                # Targeted data collection puts the gripper behind the cube.
                # S1's movement-onset frames often have a tool above the cube;
                # small horizontal branches there never establish contact.
                obj=base.obj.pose.p.clone();target=obj.clone()
                gap=.065 if m['stage']=='pre' else .040
                target[:,0]-=gap
                target[:,1]+=(int(m['trajectory'].split('_')[-1])%5-2)*.008
                target[:,2]+=.085
                for t in range(14):
                    delta=((target-base.agent.tcp.pose.p)/.1).clamp(-.3,.3)
                    step(base,torch.cat([delta,-torch.ones((B,1),device=base.device)],-1),False)
                target[:,2]=obj[:,2]+.010
                for t in range(12):
                    delta=((target-base.agent.tcp.pose.p)/.1).clamp(-.2,.2)
                    step(base,torch.cat([delta,-torch.ones((B,1),device=base.device)],-1),False)
            else:
                if saved_seed!=m['seed']:
                    env.reset(seed=m['seed']);base.set_state_dict(canonical(base.get_state_dict()))
                    # Script uses privileged geometry only to position the data collector.
                    obj=base.obj.pose.p.clone();target=obj.clone();target[:,2]+=.10
                    for t in range(28):
                        delta=((target-base.agent.tcp.pose.p)/.1).clamp(-.30,.30)
                        aa=torch.cat([delta,torch.ones((B,1),device=base.device)],-1)
                        step(base,aa,False)
                    target=obj.clone();target[:,2]+=.008
                    for t in range(12):
                        delta=((target-base.agent.tcp.pose.p)/.1).clamp(-.20,.20)
                        aa=torch.cat([delta,torch.ones((B,1),device=base.device)],-1)
                        step(base,aa,False)
                    pick_states['pre_close']=clone_state(base.get_state_dict())
                    aa=np.tile([0,0,0,-.5],(B,1))
                    for t in range(2):step(base,aa,False)
                    pick_states['partial_close']=clone_state(base.get_state_dict());saved_seed=m['seed']
                base.set_state_dict(pick_states[m['stage']])
            base._elapsed_steps.fill_(0)
            # Exact canonical branch initial state within each physical condition.
            s=clone_state(base.get_state_dict())
            def replicate(v):
                if isinstance(v,dict):return {k:replicate(x) for k,x in v.items()}
                return v.reshape(C,K,-1)[:,:1].expand(C,K,-1).reshape(B,-1).clone()
            base.set_state_dict(replicate(s))
            # State restoration does not rewind the PD controller's internal
            # targets/integrators. Reset them so equivalent branches start from
            # one genuinely identical control state.
            base.agent.controller.reset()
            obs0=base.get_obs();pc0,_=cloud(obs0,points);pr0=proprio(obs0)
            aa=np.tile([0,0,0,-1 if task=='push' else (1 if m['stage']=='pre_close' else -.5)],(B,1))
            _,initial=step(base,aa)
            # GPU contact solving can produce small velocity differences during
            # the common settling step. Canonicalise its resulting full state
            # once more BEFORE candidate execution, including controller reset.
            base.set_state_dict(replicate(clone_state(base.get_state_dict())))
            base.agent.controller.reset()
            obs=base.get_obs();pc1,_=cloud(obs,points);pr1=proprio(obs)
            cs=cube_state(base).reshape(C,K,13)
            state_now=base.get_state_dict()
            def error(v):
                if isinstance(v,dict):return max(error(x) for x in v.values())
                x=v.reshape(C,K,-1);return float((x-x[:,:1]).abs().max())
            gap=error(state_now)
            if gap>3e-5:raise RuntimeError(f'nonidentical branches at start: {gap}')
            D['initial_branch_state_max_error'][ri]=gap
            D['history_pointcloud'][ri]=np.stack([pc0.reshape(C,K,points,6)[:,0],pc1.reshape(C,K,points,6)[:,0]],1)
            D['history_proprio'][ri]=np.stack([pr0.reshape(C,K,25)[:,0],pr1.reshape(C,K,25)[:,0]],1)
            D['contact_initial'][ri]=npv(initial[:,-1]).reshape(C,K,3)[:,0]
            D['actions'][ri]=a;D['policy_raw_actions'][ri]=raw;D['action_was_clipped'][ri]=a!=raw
            # Store complete actual starting simulator state for reproduction.
            g=f.create_group(f'initial_sim_state/{ri}')
            def put_state(group,v):
                for key,x in v.items():
                    if isinstance(x,dict):put_state(group.create_group(key),x)
                    else:group.create_dataset(key,data=npv(x).reshape(C,K,-1)[:,0],compression='gzip')
            put_state(g,state_now)
            positions=[cs];tcps=[npv(base.agent.tcp.pose.p).reshape(C,K,3)]
            maxes=[];sums=[];fractions=[];success=[];grasped=[]
            substeps=[]
            for t in range(H):
                info,imp=step(base,np.tile(a[:,t],(C,1)))
                # The per-step flattened tensor is written after allocation below.
                substeps.append(npv(imp).reshape(C,K,imp.shape[1],3))
                positions.append(cube_state(base).reshape(C,K,13));tcps.append(npv(base.agent.tcp.pose.p).reshape(C,K,3))
                maxes.append(npv(imp.max(1).values).reshape(C,K,3));sums.append(npv(imp.sum(1)).reshape(C,K,3))
                fractions.append(npv((imp.sum(-1)>1e-5).float().mean(1)).reshape(C,K))
                success.append(npv(info['success']).reshape(C,K))
                gg=base.agent.is_grasping(base.obj) if task=='pick' else torch.zeros(B,device=base.device,dtype=torch.bool)
                grasped.append(npv(gg).reshape(C,K))
            pc,visible=cloud(base.get_obs(),points)
            D['future_pointcloud'][ri]=pc.reshape(C,K,points,6);D['future_proprio'][ri]=proprio(base.get_obs()).reshape(C,K,25)
            D['cube_states'][ri]=np.stack(positions,2);D['tcp_positions'][ri]=np.stack(tcps,2)
            D['contact_max'][ri]=np.stack(maxes,2);D['contact_sum'][ri]=np.stack(sums,2)
            sub=np.zeros((C,K,H,max(s.shape[2] for s in substeps),3),dtype='float32')
            for tt,sx in enumerate(substeps):sub[:,:,tt,:sx.shape[2]]=sx
            if 'contact_substeps' not in D:D['contact_substeps']=ds('contact_substeps',(R,*sub.shape),'float32')
            D['contact_substeps'][ri]=sub
            D['contact_fraction'][ri]=np.stack(fractions,2);D['success'][ri]=np.stack(success,2)
            D['grasped'][ri]=np.stack(grasped,2);D['visible_pixels'][ri]=visible.reshape(C,K)
            if ri<2:
                import imageio.v2 as imageio
                frames=npv(env.render())
                for k in [0,4,8,12,16]:imageio.imwrite(out/f'root{ri:03d}_branch{k:02d}.png',frames[k])
            f.flush()
            ct=np.stack(maxes,2).sum(-1)>1e-5
            print(json.dumps(dict(task=task,root=ri+1,total=R,contact=float(ct.any(-1).mean()),
                max_motion_mm=float(np.linalg.norm(positions[-1][...,:3]-positions[0][...,:3],axis=-1).max()*1000),
                seconds=time.time()-start)),flush=True)
    if original:original.close()
    env.close();save_json(out/'completion.json',dict(completed=True,roots=R,scenes=len(set(m['trajectory'] for m in metas)),
        transitions=R*C*K,seconds=time.time()-start,substeps_per_control=int(initial.shape[1]),dataset_bytes=(out/'branches.h5').stat().st_size))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['push','pick'],required=True)
    p.add_argument('--out',required=True);p.add_argument('--scenes',type=int,default=48);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    torch.set_num_threads(4);generate(a.task,Path(a.out),a.scenes,pilot=a.pilot)
