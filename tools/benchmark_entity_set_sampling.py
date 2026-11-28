"""Bounded native sampling throughput check; no policy updates or training run."""
import argparse,json,time,traceback,copy
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.entity_set_policy import EntitySetPolicy
from training.spatial_draft import sample_plans
from training.process_rollout import ProcessRollouts


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=16);p.add_argument('--max-batch',type=int,default=32);p.add_argument('--battles-per-wave',type=int);p.add_argument('--device',default='cuda:0');p.add_argument('--inference-devices',nargs='+');p.add_argument('--legacy',action='store_true');args=p.parse_args()
 count=args.battles_per_wave or args.workers
 torch.set_num_threads(1);torch.manual_seed(410)
 source=json.loads(Path('visualization/ai-replays/hybrid240-train-7de39e42c60c2680139d1a34.json').read_text())
 s,profile=source['scenario'],source['profile']
 s.update(policy_input_encoding='typed-entities-v1',policy_entity_set_draft=True,policy_entity_set_current=True,
          policy_native_positions=True,policy_position_subdivisions=2,policy_wait_ticks=[8,16,32,64,128,256,512,1024,2048])
 model=EntitySetPolicy(native_positions=True,layers=2).to(args.device)
 start=time.monotonic();drafted=sample_plans(model.draft,[(s,profile)]*(2*count))
 print(json.dumps(dict(stage='drafted',plans=len(drafted),seconds=time.monotonic()-start)),flush=True)
 if args.legacy:
  from training.spatial_models import SharedSpatialPolicy
  del model;torch.cuda.empty_cache()
  model=SharedSpatialPolicy(recurrent=True,architecture='hybrid',map_channels=32,residual_blocks=2,
      input_encoding='typed-entities-v1',native_positions=True,memory_architecture='causal-transformer').to(args.device)
  s=dict(s);s.pop('policy_entity_set_current',None);s.pop('policy_entity_set_draft',None)
 devices=args.inference_devices or [args.device]
 if devices[0]!=args.device or (args.legacy and len(devices)>1):raise ValueError('Invalid inference devices')
 replicas=[model]
 for device in devices[1:]:
  replica=copy.deepcopy(model).to(device)
  object.__setattr__(replica.combat,'backbone',replica.backbone)
  object.__setattr__(replica.draft,'backbone',replica.backbone)
  replicas.append(replica)
 waves=[]
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True) as env:
  with ProcessRollouts(model.combat,env,workers=args.workers,max_batch=args.max_batch,wait_seconds=.003,
                       packed_observations=True,packed_trajectories=True,inference_models=[r.combat for r in replicas]) as pool:
   for wave in range(2):
    begin=time.monotonic();before=pool.stats()
    pending=[pool.submit(s,profile,plan,version=0,layout_id='sampling-preflight',label='preflight') for plan,_ in drafted[wave*count:(wave+1)*count]]
    samples=[future.result(timeout=900) for future in pending];elapsed=time.monotonic()-begin;after=pool.stats()
    calls=after['inference_requests']-before['inference_requests'];batches=after['inference_batches']-before['inference_batches']
    row=dict(wave=wave+1,cold=(wave==0),battles=len(samples),seconds=elapsed,battles_per_minute=60*len(samples)/elapsed,
             decisions=sum(len(steps) for _,steps in samples),rejected=sum(e['rejected_commands'] for e,_ in samples),
             inference_requests=calls,inference_batches=batches,mean_inference_batch=calls/max(1,batches),
             inference_seconds=after['inference_seconds']-before['inference_seconds'],
             mean_battle_reset_seconds=sum(e['timings']['reset'] for e,_ in samples)/len(samples),
             inference_device_requests={k:v-before['inference_device_requests'].get(k,0) for k,v in after['inference_device_requests'].items()})
    waves.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
    assert all(e['outcome']['ended'] for e,_ in samples) and row['rejected']==0
 report=dict(workers=args.workers,max_batch=args.max_batch,battles_per_wave=count,inference_devices=devices,architecture='legacy-hybrid-transformer' if args.legacy else 'entity-set',waves=waves,scope='Two bounded native rollout waves on one layout with independent model-drafted armies; no optimizer update; warm throughput is not a comparative learning result')
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
