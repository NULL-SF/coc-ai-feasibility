"""Real original CPU battles plus a GPU PPO update for every study architecture."""
import json,time,gc,os
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.spatial_models import SharedSpatialPolicy
from training.shared_learner import SharedPPOLearner
from training.layout_tasks import task_from_record
from training.process_rollout import ProcessRollouts
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');STUDY=ROOT/os.environ.get('COC_GRPO_PREFLIGHT_STUDY','hybrid-grpo-study-20261120')
def main():
 from training.group_relative import group_advantages
 torch.set_num_threads(1);torch.manual_seed(17);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 protocol=json.loads((STUDY/'protocol.json').read_text());records=[r for r in json.loads(Path(protocol['catalog']).read_text())['eligible'] if r['split']=='train'];start=time.monotonic()
 cfg=json.loads((Path(protocol['arms'][0]['directory'])/'config.json').read_text())
 model=SharedSpatialPolicy(architecture='hybrid',map_channels=32,native_positions=True,input_encoding=cfg.get('input_encoding','legacy'),memory_architecture=cfg.get('memory_architecture','gru'),memory_context=cfg.get('memory_context',128)).to(cfg.get('training_devices',['cuda:0'])[0]).eval()
 if cfg.get('initial_checkpoint'):
  state=torch.load(cfg['initial_checkpoint'],map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
 learner=SharedPPOLearner(model,advantage_method='grpo',learning_rate=cfg['lr'],backbone_learning_rate=cfg['lr']/3,epochs=1,minibatch_episodes=8,target_kl=cfg.get('target_kl'),adaptive_kl=cfg.get('adaptive_kl',False),entropy=0.);learner.numeric_replay=True;learner.vectorized_recurrent=True
 critic=[p.detach().clone() for p in model.combat.value.parameters()]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env,ProcessRollouts(model.combat,env,workers=4,max_batch=8,wait_seconds=.003,packed_observations=True,packed_trajectories=True,delta_transport=cfg.get('runtime_overrides',{}).get('delta_transport',False),direct_delta=cfg.get('runtime_overrides',{}).get('direct_delta',False)) as pool:
  jobs=[]
  for i,item in enumerate(records[:2]):
   s,_=task_from_record(item,1500000+i);s.update(policy_position_subdivisions=2,policy_native_positions=True,policy_wait_ticks=cfg['wait_ticks'])
   if cfg.get('input_encoding')=='typed-entities-v1':s['policy_input_encoding']='typed-entities-v1'
   jobs.extend([pool.submit(s,cfg['fixed_attack']['profile'],cfg['fixed_attack']['plan'],version=0,layout_id=item['entry']['id'],label='grpo-preflight') for _ in range(8)])
  results=[f.result() for f in jobs];assert all(e['rejected_commands']==0 for e,_ in results)
  entries=[];groups=[]
  for first in range(0,16,8):
   values,diag=group_advantages([e['score'] for e,_ in results[first:first+8]]);groups.append(diag)
   for (e,steps),a in zip(results[first:first+8],values):entries.append(dict(version=0,combat=steps,group_advantage=a))
  assert any(not g['zero_variance'] for g in groups),groups
  from copy import deepcopy
  import random
  from training.multigpu_grpo import MultiGPUGroupLearner
  distributed_model=deepcopy(model)
  learner.minibatch_episodes=16
  parallel=MultiGPUGroupLearner(distributed_model,devices=cfg.get('training_devices',['cuda:0','cuda:2','cuda:3','cuda:4']),advantage_method='grpo',learning_rate=cfg['lr'],backbone_learning_rate=cfg['lr']/3,epochs=1,minibatch_episodes=16,target_kl=cfg.get('target_kl'),adaptive_kl=cfg.get('adaptive_kl',False),entropy=0.)
  model.train();distributed_model.train();random.seed(17);stats=learner.update(entries)
  random.seed(17);parallel_stats=parallel.update(entries)
  a=torch.cat([p.grad.flatten().cpu() for p in model.parameters() if p.grad is not None]);b=torch.cat([p.grad.flatten().cpu() for p in distributed_model.parameters() if p.grad is not None])
  relative_error=float((a-b).norm()/a.norm().clamp_min(1e-12));cosine=float(torch.nn.functional.cosine_similarity(a.double(),b.double(),dim=0))
  assert relative_error<.002 and cosine>.9999,(relative_error,cosine)
  assert parallel_stats['optimizer_steps']>0 and parallel_stats['initial_replay_max_abs_log_ratio']<.001,parallel_stats
  assert all(torch.equal(a,b) for a,b in zip(critic,distributed_model.combat.value.parameters()))
  assert stats['initial_replay_max_abs_log_ratio']<.001 and stats['optimizer_steps']>0 and stats['parameter_deltas']['backbone']>0 and stats['maximum_minibatch_kl']<.1,stats
  assert all(torch.equal(a,b) for a,b in zip(critic,model.combat.value.parameters()))
  assert all(p.grad is None for p in model.combat.value.parameters())
 report=dict(passed=True,total_battles=16,groups=groups,stats=stats,critic_unchanged=True,initialization='checkpoint' if cfg.get('initial_checkpoint') else 'fresh-random',kl_stop_enabled=learner.target_kl is not None,kl_adaptive_lr=learner.adaptive_kl,multigpu=parallel_stats,gradient_relative_error=relative_error,gradient_cosine=cosine,seconds=time.monotonic()-start,scope='Original CPU battles,hybrid native GPU GRPO actor update;diagnostic weights discarded.')
 (STUDY/'preflight.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
