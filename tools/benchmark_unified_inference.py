"""Same frozen actor, 32 native workers, 32 cases/group8, warm ABBA 1 vs 4 GPUs."""
import argparse,json,time,statistics,hashlib
from copy import deepcopy
from pathlib import Path
import torch
from training.unified_policy import UnifiedAttackPolicy,UnifiedPolicyConfig,policy_from_manifest
from training.unified_learner import UnifiedGRPOLearner
from training.unified_process_rollout import UnifiedProcessRollouts
from training.layout_tasks import training_case,task_from_record,permanent_attack_profile


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('runs/unified-tick-v2-20261122/inference-benchmark.json'))
 p.add_argument('--catalog',type=Path,default=Path('runs/full-attack-coverage-20261122/catalog-permanent.json'));p.add_argument('--checkpoint',type=Path,default=Path('runs/unified-tick-v2-20261122/cli-smoke/latest.pt'))
 p.add_argument('--devices',nargs='+',default=['cuda:0','cuda:1','cuda:3','cuda:4']);p.add_argument('--workers',type=int,default=32)
 a=p.parse_args();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False);model=policy_from_manifest(saved['manifest']).to(a.devices[0]);
 if saved['manifest']!=model.checkpoint_manifest():raise ValueError('Inference benchmark checkpoint protocol mismatch')
 model.load_state_dict(saved['model'])
 replicas=[model]+[deepcopy(model).to(d) for d in a.devices[1:]]
 catalog=json.loads(a.catalog.read_text());panels=[[training_case(catalog,100+p*4+i,seed=20261122) for i in range(4)] for p in range(2)]
 report=dict(scope='32 CPU workers; same frozen unified checkpoint;32 cases grouped8; native engine starts after each draft; full collection includes draft, combat and weight synchronization; cache invalidated per trial as after optimizer updates.',workers=a.workers,batch_size=32,group_size=8,devices=a.devices,architecture=model.checkpoint_manifest(),checkpoint=str(a.checkpoint),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),checkpoint_version=saved.get('version'),checkpoint_optimizer_steps=saved.get('total_optimizer_steps'),trials=[])
 a.output.parent.mkdir(parents=True,exist_ok=True)
 def save():a.output.write_text(json.dumps(report,indent=2)+'\n')
 def sync():
  for d in a.devices:torch.cuda.synchronize(d)
 with UnifiedProcessRollouts(model,workers=a.workers,max_batch=32,inference_models=replicas) as pool:
  def trial(actors,panel,warmup=False):
   pool.inference_models=replicas[:actors]
   for m in replicas:
    if hasattr(m.backbone,'typed_encoder'):m.backbone.typed_encoder._cache_signature=None
    elif hasattr(m.backbone,'clear_inference_cache'):m.backbone.clear_inference_cache()
   sync();before=pool.stats();calls=list(pool.device_calls);began=time.perf_counter()
   UnifiedGRPOLearner.synchronize(model,replicas[1:actors]);sync();weight=time.perf_counter()-began
   futures=[]
   for i in range(32):
    item=panels[panel][i//8];s,_=task_from_record(item,870000+panel*32+i)
    futures.append(pool.submit_episode(s,permanent_attack_profile(item['entry']['townhall']),version=0,layout_id=item['entry']['id'],seed=870000+panel*32+i,device_index=(i//8)%actors))
   episodes=[pool.episode_result(f) for f in futures];sync();elapsed=time.perf_counter()-began;after=pool.stats()
   row=dict(actors=actors,panel=panel,warmup=warmup,collection_seconds=elapsed,weight_sync_seconds=weight,battles_per_minute=1920/elapsed,
            draft_decisions=sum(sum(s['observation']['phase']=='draft' for s in e['steps']) for e in episodes),combat_decisions=sum(sum(s['observation']['phase']=='battle' for s in e['steps']) for e in episodes),
            inference_service_seconds=after['inference_seconds']-before['inference_seconds'],inference_requests=after['inference_requests']-before['inference_requests'],inference_batches=after['inference_batches']-before['inference_batches'],
            mean_inference_batch=(after['inference_requests']-before['inference_requests'])/max(1,after['inference_batches']-before['inference_batches']),
            inference_device_requests={d:pool.device_calls[i]-calls[i] for i,d in enumerate(a.devices)},
            scores=[e['score'] for e in episodes],plans=[e['plan'] for e in episodes],rejected_commands=sum(e['rejected_commands'] for e in episodes))
   assert row['rejected_commands']==0
   assert all(s['observation']['typed_entities']['numeric_nodes']==3 for e in episodes for s in e['steps'])
   report['trials'].append(row);save();print(json.dumps({k:v for k,v in row.items() if k not in ('plans','scores')}),flush=True)
   return episodes
  # Exclude native cold startup and warm both actor configurations.
  trial(1,0,True);trial(4,0,True)
  samples=None
  for panel,order in enumerate(((1,4),(4,1))):
   for actors in order:samples=trial(actors,panel)
  torch.save(samples,a.output.with_suffix('.episodes.pt'))
 report['summary']=[dict(actors=n,seconds=statistics.mean(t['collection_seconds'] for t in report['trials'] if not t['warmup'] and t['actors']==n)) for n in (1,4)]
 one,four=[x['seconds'] for x in report['summary']];report['four_actor_speedup']=one/four;report['selected_actors']=4 if four<one*.97 else 1
 report['paired_outputs']=[dict(panel=p,identical_plans=next(t['plans'] for t in report['trials'] if not t['warmup'] and t['panel']==p and t['actors']==1)==next(t['plans'] for t in report['trials'] if not t['warmup'] and t['panel']==p and t['actors']==4)) for p in range(2)]
 report['state']='complete';report['limits']='Two panels, one paired observation per mode per panel; shared machine background workload. Cross-device floating point/native RNG can affect trajectories; end-to-end elapsed time selects modes, not isolated GPU forward time.'
 save();print(json.dumps({k:v for k,v in report.items() if k not in ('trials','architecture')}),flush=True)
if __name__=='__main__':main()
