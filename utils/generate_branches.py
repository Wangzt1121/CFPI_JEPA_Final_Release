"""Real contact branches with project-local physical conditions and trajectory splits."""
from __future__ import annotations
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
import argparse
import hashlib
import json
from pathlib import Path
import time

import gymnasium as gym
import h5py
import numpy as np
import sapien.physx as physx
import torch
from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv
from mani_skill.utils.registration import register_env
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils

CONDITIONS = [(0.03, 0.5), (0.25, 1.0), (0.7, 2.0), (1.4, 0.7), (0.5, 1.5), (2.0, 3.0)]
FAMILIES = ['nominal', 'slow_nominal', 'pause', 'reverse', 'push_soft', 'push_medium',
            'push_fast', 'left', 'right', 'diagonal_left', 'diagonal_right', 'lift_away']

@register_env('S1ContactPushCube-v0', max_episode_steps=100)
class ContactPushCube(PushCubeEnv):
    def __init__(self, *args, physical_conditions=None, branches_per_condition=12, **kwargs):
        self.s1_conditions = physical_conditions or CONDITIONS
        self.s1_branches = branches_per_condition
        super().__init__(*args, **kwargs)

    @property
    def _default_sensor_configs(self):
        # A fixed second RGB-D view reduces gripper occlusion. Neither camera
        # depends on the cube's privileged pose or on its hidden physics.
        return super()._default_sensor_configs + [CameraConfig(
            'side_camera', pose=sapien_utils.look_at(eye=[-.25,.4,.5], target=[.1,0,.05]),
            width=128,height=128,fov=np.pi/2,near=.01,far=100)]

    def _load_scene(self, options):
        super()._load_scene(options)
        self.s1_material_readback = []
        for i, body in enumerate(self.obj._bodies):
            mu, scale = self.s1_conditions[i // self.s1_branches]
            material = physx.PhysxMaterial(mu, mu, 0.0)
            before = float(body.mass)
            body.mass = before * scale
            body.inertia = np.asarray(body.inertia) * scale
            for shape in body.get_collision_shapes():
                shape.set_physical_material(material)
            actual = body.get_collision_shapes()[0].get_physical_material()
            self.s1_material_readback.append(dict(friction=float(actual.dynamic_friction),
                mass=float(body.mass), mass_scale=float(scale), nominal_mass=before))

def npv(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

def state_at(group, t, batch, device):
    return {k: state_at(v, t, batch, device) if isinstance(v, h5py.Group) else
            torch.as_tensor(np.asarray(v[t:t+1]), device=device).expand(batch, -1).clone()
            for k, v in group.items()}

def proprio(obs):
    return np.concatenate([npv(obs['agent']['qpos']), npv(obs['agent']['qvel']),
                           npv(obs['extra']['tcp_pose'])], axis=-1).astype('float32')

def sample_cloud(obs, points=512):
    xyz = npv(obs['pointcloud']['xyzw'])
    rgb = npv(obs['pointcloud']['rgb'])
    result, counts = [], []
    for x, c in zip(xyz, rgb):
        valid = (x[:, 3] > 0) & np.isfinite(x).all(-1)
        # The crop is fixed in world coordinates; blue cue uses visible RGB, never actor IDs.
        work = valid & (x[:, 0] > -.35) & (x[:, 0] < .5) & (np.abs(x[:, 1]) < .35) & (x[:, 2] > .012) & (x[:, 2] < .4)
        blue = work & (c[:, 2] > 1.25 * c[:, 0]) & (c[:, 2] > 1.25 * c[:, 1]) & (c[:, 2] > 65)
        ids = np.flatnonzero(work)
        if not len(ids):
            ids = np.flatnonzero(valid)
        obj = np.flatnonzero(blue)
        # Deterministic pixel quantiles preserve comparison across duplicated branches.
        take = lambda a, n: a[np.linspace(0, len(a)-1, n).astype(int)]
        select = np.concatenate([take(obj, points//2), take(ids, points-points//2)]) if len(obj) else take(ids, points)
        result.append(np.concatenate([x[select, :3], c[select].astype('float32')/255], axis=-1))
        counts.append(int(len(obj)))
    return np.asarray(result, dtype='float32'), np.asarray(counts, dtype='int32')

def make_actions(raw, horizon):
    original = np.pad(raw[:horizon], ((0,max(0,horizon-len(raw))), (0,0)), mode='edge')
    nominal = np.clip(original, -1, 1)
    actions = np.repeat(nominal[None], len(FAMILIES), axis=0)
    actions[1, :, :3] *= .35
    actions[2, :, :3] = 0
    actions[3, :, :3] *= -.5
    for i, vec in enumerate([[.15,0,0],[.35,0,0],[.65,0,0],[0,.35,0],[0,-.35,0],
                              [.35,.2,0],[.35,-.2,0],[0,0,.35]], start=4):
        actions[i, :, :3] = vec
        actions[i, :, 3] = -1
    intended=actions.copy()
    intended[0]=original
    return original.astype('float32'), intended.astype('float32'), np.clip(intended,-1,1).astype('float32')

def select_roots(source, n_traj, seed):
    candidates = []
    with h5py.File(source,'r') as f:
        for name in sorted(f, key=lambda x: int(x.split('_')[-1])):
            if not name.startswith('traj_'): continue
            g=f[name]
            xy=np.asarray(g['env_states/actors/cube'][:, :2])
            motion=np.linalg.norm(np.diff(xy,axis=0),axis=-1)
            onset=np.flatnonzero(motion > .002)
            if len(onset) and 2 <= onset[0] < len(motion)-3:
                i=int(onset[0]); candidates.append((name, i))
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(candidates))[:n_traj]
    chosen=[candidates[i] for i in order]
    ntrain=max(1,int(len(chosen)*2/3)); nval=max(1,(len(chosen)-ntrain)//2)
    roots=[]
    for j,(name,onset) in enumerate(chosen):
        split='train' if j<ntrain else 'val' if j<ntrain+nval else 'test'
        for stage,t in [('pre_contact',onset-2),('initial_contact',onset),('pushing',onset+2)]:
            roots.append(dict(trajectory=name, step=t, stage=stage, split=split))
    return roots

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root', default='.')
    parser.add_argument('--out', required=True)
    parser.add_argument('--n-traj', type=int, default=48)
    parser.add_argument('--horizon', type=int, default=6)
    parser.add_argument('--points', type=int, default=512)
    parser.add_argument('--seed', type=int, default=1951)
    parser.add_argument('--conditions', type=int, default=6)
    args=parser.parse_args()
    torch.set_num_threads(4)
    root=Path(args.root); out=root/args.out
    out.mkdir(parents=True,exist_ok=False)
    source=root/'data/raw/demos/PushCube-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5'
    selected=select_roots(source,args.n_traj,args.seed)
    conditions=CONDITIONS[:args.conditions]
    C=len(conditions); K=len(FAMILIES); R=len(selected); H=args.horizon; N=args.points
    (out/'design.json').write_text(json.dumps(dict(source=str(source),roots=selected,
        conditions=[dict(id=i,friction=x[0],mass_scale=x[1],role='train_id' if i<4 else 'held_out_physics') for i,x in enumerate(conditions)],
        families=FAMILIES,seed=args.seed,horizon=H,points=N,control_mode='pd_ee_delta_pos',control_hz=20,position_action_scale_m=.1,cameras=['base_camera','side_camera'],split_rule='Original trajectory kept in one scene split across every state and condition; conditions >=4 never used in training.',
        physical_parameters_as_model_input=False,contact_sample='Pairwise impulse at last physics substep of each control step; not integrated continuous contact'),indent=2),encoding='utf-8')
    env=gym.make('S1ContactPushCube-v0',num_envs=C*K,physical_conditions=conditions,branches_per_condition=K,
        obs_mode='pointcloud',sim_backend='physx_cuda',control_mode='pd_ee_delta_pos',render_mode='rgb_array')
    env.reset(seed=0)
    base=env.unwrapped
    links=[x for x in base.agent.robot.links if x.name in ['panda_hand','panda_leftfinger','panda_rightfinger']]
    if len(links)!=3: raise RuntimeError('Expected three robot contact links: '+str([x.name for x in links]))
    (out/'physics_readback.json').write_text(json.dumps(base.s1_material_readback,indent=2),encoding='utf-8')
    first=time.monotonic()
    with h5py.File(source,'r') as original, h5py.File(out/'branches.h5','w') as f:
        def ds(name,shape,dtype='float32'):
            return f.create_dataset(name,shape=shape,dtype=dtype,compression='gzip',compression_opts=1)
        datasets={
            'history_pointcloud':ds('history_pointcloud',(R,2,N,6)),
            'history_proprio':ds('history_proprio',(R,2,25)),
            'start_cube_state':ds('start_cube_state',(R,13)),
            'actions':ds('actions',(R,K,H,4)),
            'policy_raw_actions':ds('policy_raw_actions',(R,K,H,4)),
            'action_was_clipped':ds('action_was_clipped',(R,K,H,4),'bool'),
            'source_raw_actions':ds('source_raw_actions',(R,H,4)),
            'future_pointcloud':ds('future_pointcloud',(R,C,K,N,6)),
            'future_proprio':ds('future_proprio',(R,C,K,25)),
            'cube_states':ds('cube_states',(R,C,K,H+1,13)),
            'tcp_positions':ds('tcp_positions',(R,C,K,H+1,3)),
            'contact_impulse':ds('contact_impulse',(R,C,K,H)),
            'success':ds('success',(R,C,K,H),'bool'),
            'visible_blue_pixels':ds('visible_blue_pixels',(R,C,K),'int32'),
            'initial_state_max_error':ds('initial_state_max_error',(R,)),
            'initial_sampled_cloud_max_difference':ds('initial_sampled_cloud_max_difference',(R,)),
        }
        for ri,meta in enumerate(selected):
            g=original[meta['trajectory']]; t=meta['step']
            state=state_at(g['env_states'],t,C*K,base.device)
            prev=state_at(g['env_states'],t-1,C*K,base.device)
            base.set_state_dict(prev)
            previous=base.get_obs()
            prev_pc,_=sample_cloud(previous,N); prev_prop=proprio(previous)
            base.set_state_dict(state)
            base._elapsed_steps.fill_(0)
            obs=base.get_obs()
            current_pc,_=sample_cloud(obs,N); current_prop=proprio(obs)
            actual=base.get_state_dict()
            max_error=max(float(torch.max(torch.abs(actual[cat][key]-value))) for cat,entries in state.items() for key,value in entries.items())
            if max_error>2e-5: raise RuntimeError('Restore mismatch '+str(max_error))
            # Batched render quantisation can change pixel-quantile samples. All groups
            # use the same canonical initial visual input; simulator state is checked above.
            datasets['initial_sampled_cloud_max_difference'][ri]=float(np.max(np.abs(current_pc-current_pc[0:1])))
            raw,intended,actions=make_actions(np.asarray(g['actions'][t:t+H]),H)
            datasets['history_pointcloud'][ri]=np.stack([prev_pc[0],current_pc[0]])
            datasets['history_proprio'][ri]=np.stack([prev_prop[0],current_prop[0]])
            datasets['start_cube_state'][ri]=np.asarray(g['env_states/actors/cube'][t])
            datasets['actions'][ri]=actions; datasets['source_raw_actions'][ri]=raw
            datasets['policy_raw_actions'][ri]=intended
            datasets['action_was_clipped'][ri]=intended!=actions
            datasets['initial_state_max_error'][ri]=max_error
            positions=[npv(base.get_state_dict()['actors']['cube']).copy()]
            tcps=[npv(base.agent.tcp.pose.p).copy()]; contacts=[]; successes=[]
            for h in range(H):
                a=np.tile(actions[:,h],(C,1))
                # Camera is only needed at the endpoints; step dynamics are unchanged.
                saved=base._obs_mode; base._obs_mode='none'
                try: _,_,_,_,info=base.step(torch.as_tensor(a,device=base.device))
                finally: base._obs_mode=saved
                positions.append(npv(base.get_state_dict()['actors']['cube']).copy())
                tcps.append(npv(base.agent.tcp.pose.p).copy())
                impulse=sum(torch.linalg.norm(base.scene.get_pairwise_contact_impulses(base.obj,link),dim=-1) for link in links)
                contacts.append(npv(impulse));successes.append(npv(info['success']))
            obs=base.get_obs(); cloud,visible=sample_cloud(obs,N)
            datasets['future_pointcloud'][ri]=cloud.reshape(C,K,N,6)
            datasets['future_proprio'][ri]=proprio(obs).reshape(C,K,25)
            datasets['cube_states'][ri]=np.stack(positions,axis=1).reshape(C,K,H+1,13)
            datasets['tcp_positions'][ri]=np.stack(tcps,axis=1).reshape(C,K,H+1,3)
            datasets['contact_impulse'][ri]=np.stack(contacts,axis=1).reshape(C,K,H)
            datasets['success'][ri]=np.stack(successes,axis=1).reshape(C,K,H)
            datasets['visible_blue_pixels'][ri]=visible.reshape(C,K)
            if ri<3:
                import imageio.v2 as imageio
                frames=npv(env.render())
                for b in [0,2,5,8]: imageio.imwrite(out/f'root{ri:03d}_branch{b:02d}.png',frames[b])
            f.flush()
            displacement=np.linalg.norm(np.stack(positions,axis=1)[:,-1,:2]-positions[0][:,:2],axis=-1)
            print(json.dumps(dict(root=ri+1,total=R,source=meta,max_motion_m=float(displacement.max()),median_motion_m=float(np.median(displacement)),seconds=round(time.monotonic()-first,2))),flush=True)
            time.sleep(.03)
    env.close()
    result=dict(roots=R,conditions=C,branches=K,transitions=R*C*K,horizon=H,seconds=time.monotonic()-first,
                dataset_bytes=(out/'branches.h5').stat().st_size,completed=True)
    (out/'completion.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__': main()
