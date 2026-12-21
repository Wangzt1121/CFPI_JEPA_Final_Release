"""Evaluate the released RDT-1B ManiSkill policy on the CFPI reset suites."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys

from PIL import Image
import torch
import yaml

from run_ms_diffusion_cfpi import ROOT, UPSTREAM, CASES, TASK_IDS, scene

sys.path.insert(0, str(UPSTREAM))
from scripts.maniskill_model import RoboticDiffusionTransformerModel


class RdtWithPublishedLanguageEmbeddings(RoboticDiffusionTransformerModel):
    def get_text_encoder(self, unused):
        # The authors publish the exact per-task embeddings used below.
        return None, torch.nn.Identity()


@torch.inference_mode()
def run_episode(policy, label, task, material, seed, lang, env):
    obs, _ = env.reset(seed=[seed])
    base = env.unwrapped
    actor = base.cube if task == 'pick' else base.cubeA
    pose = actor.pose.raw_pose[0].cpu().tolist()
    def frame():
        return Image.fromarray(env.render().squeeze(0).detach().cpu().numpy())
    history = deque((None,frame()),maxlen=2)
    t = 0
    end = seen = False
    while t < 50:
        images = [x for image in history for x in (image,None,None)]
        proprio = obs['agent']['qpos'][:, :-1]
        actions = policy.step(proprio,images,lang).squeeze(0)[::4]
        if actions.ndim != 2 or actions.shape[1] != 8 or not torch.isfinite(actions).all():
            raise ValueError(f'Invalid actions {actions.shape}')
        for action in actions:
            obs,_,_,_,info = env.step(action[None])
            history.append(frame())
            t += 1
            end = bool(info['success'].item())
            seen |= end
            if t >= 50:
                break
    return dict(method='rdt',suite=label,task=task,material=material,seed=seed,condition='normal',
                source_scene='cfpi',control_mode='pd_joint_pos',horizon=t,initial_pose=pose,
                success_at_end=end,success_once=seen)



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', nargs='+', choices=list(CASES), required=True)
    p.add_argument('--limit', type=int, default=48)
    p.add_argument('--out', type=Path, required=True)
    opt=p.parse_args()
    assert 1 <= opt.limit <= 48
    w=ROOT/'weights/maniskill_comparators'
    args=yaml.safe_load((UPSTREAM/'configs/base.yaml').read_text())
    torch.set_num_threads(2)
    policy=RdtWithPublishedLanguageEmbeddings(args,pretrained_vision_encoder_name_or_path=str(w/'siglip-so400m-patch14-384'))
    ck=torch.load(w/'mp_rank_00_model_states.pt',map_location='cpu',weights_only=False)
    policy.policy.load_state_dict(ck['module'],strict=True)
    del ck
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    done=set()
    if opt.out.exists():
        for line in opt.out.read_text().splitlines():
            x=json.loads(line)
            done.add((x['suite'],x['task'],x['seed']))
    with opt.out.open('a',encoding='utf-8') as fd:
        for label in opt.suite:
            for task,material,first in CASES[label]:
                lang=torch.load(w/'lang_embeds'/f'text_embed_{TASK_IDS[task]}.pt',map_location='cuda',weights_only=True)
                if not isinstance(lang,torch.Tensor) or lang.ndim != 3:
                    raise TypeError(f'Unexpected published embedding type {type(lang)}')
                env,_=scene(task,[first],material,False,50)
                try:
                    for seed in range(first,first+opt.limit):
                        if (label,task,seed) in done:
                            continue
                        torch.manual_seed(seed)
                        episode=run_episode(policy,label,task,material,seed,lang,env)
                        line=json.dumps(episode)
                        print(line,flush=True)
                        print(line,file=fd,flush=True)
                finally:
                    env.close()

if __name__=='__main__':
    main()

