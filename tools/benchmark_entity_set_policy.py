"""Measure policy-only compute on saved real typed observations; no training."""
import argparse,json,pickle,time,gc
from pathlib import Path
import torch
from training.entity_set_policy import EntitySetPolicy
from training.spatial_models import SharedSpatialPolicy


def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2');p.add_argument('--batch',type=int,default=8);p.add_argument('--output',type=Path,required=True);p.add_argument('--query-chunk',type=int,default=256);args=p.parse_args()
 torch.set_num_threads(1);torch.manual_seed(17);torch.cuda.set_device(args.device)
 path=Path('runs/attack-model-research-20261119-max/fixed-army-anchors/typed-memory-comparison-20261121-final/real-observations.pkl')
 obs=pickle.load(path.open('rb'))[:args.batch]
 if len(obs)!=args.batch:raise ValueError('Not enough observations')
 report=[]
 for name in ('old-hybrid','entity-set'):
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(args.device)
  if name=='old-hybrid':model=SharedSpatialPolicy(recurrent=False,architecture='hybrid',map_channels=32,residual_blocks=2,input_encoding='typed-entities-v1',native_positions=True).to(args.device)
  else:model=EntitySetPolicy(native_positions=True,layers=2,query_chunk=args.query_chunk).to(args.device)
  if name=='entity-set':
   # Historical numeric samples are retained solely for a compute benchmark.
   # Their old context may contain history; never use them for new training.
   use_obs=[dict(o,typed_entities=dict(o['typed_entities'],schema='coc-entity-set-battle-v2')) for o in obs]
  else:use_obs=obs
  # Greedy choices are not held fixed across architectures; this tests actual
  # action-head workload rather than predicting equal semantics or accuracy.
  timings=[]
  for _ in range(4):
   torch.cuda.synchronize(args.device);start=time.perf_counter();out=model.combat.act_batch(use_obs,greedy=True)
   torch.cuda.synchronize(args.device);timings.append(time.perf_counter()-start)
  actions=[x[0] for x in out]
  times=[]
  for _ in range(3):
   model.zero_grad(set_to_none=True);torch.cuda.synchronize(args.device);start=time.perf_counter()
   lp,_,_=model.combat.evaluate_batch(use_obs,actions);(-lp.mean()).backward()
   torch.cuda.synchronize(args.device);times.append(time.perf_counter()-start)
  row=dict(model=name,batch=args.batch,device=args.device,entity_counts=[len(o['typed_entities']['entities']) for o in obs],
    action_counts=[len(o['resources']) for o in obs],act_seconds=timings,backward_seconds=times,
    peak_allocated_gib=torch.cuda.max_memory_allocated(args.device)/2**30)
  report.append(row);print(json.dumps(row),flush=True)
  del model,out,lp;gc.collect()
 args.output.parent.mkdir(parents=True,exist_ok=True)
 args.output.write_text(json.dumps(dict(rows=report,scope='same saved observations and hardware; policy-only, no native simulation or IPC; untrained policies'),indent=2)+'\n')

if __name__=='__main__':main()
