"""Instantiate official DP3 or SimpleDP3, with ManiSkill metadata only."""
import sys as _pkg_sys
from pathlib import Path as _PkgPath
_PKG_ROOT = _PkgPath(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in _pkg_sys.path:
    _pkg_sys.path.insert(0, str(_PKG_ROOT))
import config as _pkg_cfg  # noqa: E402
from common import *
def _lazy_dp3_imports():
    from omegaconf import OmegaConf
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
    from diffusion_policy_3d.policy.dp3 import DP3
    from diffusion_policy_3d.policy.simple_dp3 import SimpleDP3
    return OmegaConf, DDIMScheduler, DP3, SimpleDP3

def config(task,variant='dp3'):
    return dict(task=task,variant=variant,official_commit='47385d9d6f5bde3f2ebdf2400ecb8261cc9e6b97',
        horizon=16,n_obs_steps=2,n_action_steps=4,num_inference_steps=10,
        diffusion_step_embed_dim=128,down_dims=[512,1024,2048] if variant=='dp3' else [128,256,384],
        kernel_size=5,n_groups=8,encoder_output_dim=64,obs_as_global_cond=True,
        use_pc_color=False,pointnet_type='pointnet',condition_type='film',
        use_down_condition=True,use_mid_condition=True,use_up_condition=True,
        shape_meta=dict(action=dict(shape=[4]),obs=dict(point_cloud=dict(shape=[512,3],type='point_cloud'),agent_pos=dict(shape=[32],type='low_dim'))),
        pointcloud_encoder_cfg=dict(in_channels=3,out_channels=64,use_layernorm=True,final_norm='layernorm',normal_channel=False),
        noise_scheduler=dict(num_train_timesteps=100,beta_start=.0001,beta_end=.02,beta_schedule='squaredcos_cap_v2',
            clip_sample=True,set_alpha_to_one=True,steps_offset=0,prediction_type='sample'))

def make_policy(cfg,device='cuda'):
    OmegaConf, DDIMScheduler, DP3, SimpleDP3 = _lazy_dp3_imports()
    kw={k:v for k,v in cfg.items() if k not in ['task','variant','official_commit','noise_scheduler']}
    kw['pointcloud_encoder_cfg']=OmegaConf.create(kw['pointcloud_encoder_cfg'])
    kw['shape_meta']=OmegaConf.create(kw['shape_meta'])
    cls=DP3 if cfg['variant']=='dp3' else SimpleDP3
    return cls(noise_scheduler=DDIMScheduler(**cfg['noise_scheduler']),**kw).to(device)

def load_policy(path,device='cuda'):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    m=make_policy(ck['policy_config'],device);m.load_state_dict(ck['model']);m.to(device);m.eval();m.requires_grad_(False)
    return m,ck
