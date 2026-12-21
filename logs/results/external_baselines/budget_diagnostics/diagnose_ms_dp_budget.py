"""Same CFPI Reserved48 initial states and released DP, measured at multiple horizons."""
from pathlib import Path
import json
import time
import numpy as np
import torch
import run_ms_diffusion_cfpi as upstream

@torch.inference_mode()
def diagnose(policy, task, start, n):
    seeds=list(range(start,start+n))
    torch.manual_seed(20261220)
    stats=upstream.upstream_literal(upstream.UPSTREAM/'eval_sim/eval_dp.py','DATA_STAT')
    lo,hi,alo,ahi=[torch.tensor(stats[k],device='cuda') for k in ('state_min','state_max','action_min','action_max')]
    snapshots={}
    env,obs=upstream.scene(task,seeds,'native',False,400)
    first=np.zeros(n,dtype=int)
    try:
        for t in range(400):
            if t%8==0:
                images=env.render().cuda().float().permute(0,3,1,2)
                proprio=(obs['agent']['qpos'].cuda()-lo)/(hi-lo)*2-1
                normalized=policy.predict_action(dict(agent_pos=proprio,head_cam=images))['action_pred']
                action=(normalized+1)/2*(ahi-alo)+alo
                assert torch.isfinite(action).all()
            obs,_,_,_,info=env.step(action[:,t%8])
            end=info['success'].detach().cpu().numpy().reshape(-1).astype(bool)
            first[(first==0)&end]=t+1
            if t+1 in (50,100,200,400):
                snapshots[t+1]={'success_at_end':end.tolist(),'success_once':(first!=0).tolist(),'first_success_step':first.tolist()}
                print(json.dumps(dict(task=task,seeds=seeds,horizon=t+1,**snapshots[t+1])),flush=True)
    finally:
        env.close()
    return dict(task=task,seeds=seeds,results=snapshots)

torch.set_num_threads(2)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
m=upstream.load_baseline()
path=upstream.ROOT/'runs/ms_dp_budget_diagnostic.jsonl'
with path.open('w') as fd:
    for task,base in [('pick',5913000),('stack',5914000)]:
        print(json.dumps(diagnose(m,task,base,8)),file=fd,flush=True)
