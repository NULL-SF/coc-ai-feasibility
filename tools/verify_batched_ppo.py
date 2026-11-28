"""Compare single-state and batched PPO updates for feedforward and GRU policies."""
import copy,json,time,random
import torch
from training.spatial_models import SharedSpatialPolicy
from training.shared_learner import SharedPPOLearner
from training.curriculum import make_task
from training.spatial_draft import sample_plan
from coc_battle.spatial import SpatialObserver

torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
results=[]
for recurrent in (False,True):
 torch.manual_seed(21);base=SharedSpatialPolicy(recurrent=recurrent).cuda()
 s,p=make_task();_,ds=sample_plan(base.draft,s,p);ds[-1]['reward']=1.
 obs=SpatialObserver(s,p).build(dict(step=0,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)]),dict(observation_step=0,entities=[],deployment_mask=[1]*2304))
 cs=[];hidden=None
 for i in range(35):
  action,lp,value,hidden=base.combat.act(obs,hidden)
  cs.append(dict(observation=obs,action=action,log_prob=lp,value=value,ticks=8,reward=1. if i==34 else 0.,terminated=i==34))
 episodes=[dict(version=0,draft=ds,combat=cs)]
 models=[];timings=[]
 for batch in (False,True):
  model=copy.deepcopy(base)
  if not batch:
   def serial(observations,backbone=model.backbone):
    outputs=[backbone.forward_batch_original([o]) for o in observations]
    return tuple(torch.cat([o[k] for o in outputs]) for k in (0,1))
   model.backbone.forward_batch_original=model.backbone.forward_batch
   model.backbone.forward_batch=serial
  learner=SharedPPOLearner(model,epochs=1,minibatch_episodes=1)
  random.seed(31);torch.cuda.synchronize();start=time.perf_counter();report=learner.update(episodes);torch.cuda.synchronize()
  timings.append(time.perf_counter()-start);models.append(model)
 error=max(float((a-b).detach().abs().max()) for a,b in zip(models[0].parameters(),models[1].parameters()))
 diff=torch.cat([(a-b).detach().flatten() for a,b in zip(models[0].parameters(),models[1].parameters())]).norm()
 update=torch.cat([(a-b).detach().flatten() for a,b in zip(models[0].parameters(),base.parameters())]).norm()
 relative=float(diff/update)
 assert error<1e-4 and relative<.01,(error,relative)
 assert all(report['parameter_deltas'][p]>0 for p in ('backbone','draft','combat'))
 results.append(dict(recurrent=recurrent,serial_seconds=timings[0],batched_seconds=timings[1],speedup=timings[0]/timings[1],max_updated_parameter_error=error,relative_update_difference=relative,passed=True))
print(json.dumps(results,indent=2))
open('runs/layout-exploration-20261116/batched-ppo-audit.json','w').write(json.dumps(results,indent=2))
