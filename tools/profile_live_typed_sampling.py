"""Standalone 64-case GRU sampling profile with inference/collector cProfile."""
from pathlib import Path
import json,os,time,torch,cProfile,pstats,io
from collections import Counter
from training.process_rollout import ProcessRollouts
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
BASE=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');OUT=BASE/'typed-memory-comparison-20261121/input-optimization'

def wrap(name):
 old=getattr(ProcessRollouts,name)
 def traced(self):
  profile=cProfile.Profile();profile.enable()
  try:return old(self)
  finally:
   profile.disable();stream=io.StringIO();pstats.Stats(profile,stream=stream).strip_dirs().sort_stats('cumulative').print_stats(35)
   (OUT/(name+'-thread-profile.txt')).write_text(stream.getvalue())
 return traced

def main():
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
 for method in ['_infer_loop','_collect_loop']:setattr(ProcessRollouts,method,wrap(method))
 cfg=json.loads((BASE/'typed-memory-gru-fresh-20261121/config.json').read_text());state=torch.load(BASE/'typed-memory-gru-fresh-20261121/latest.pt',map_location='cpu',weights_only=False)
 m=SharedSpatialPolicy(architecture='hybrid',map_channels=32,native_positions=True,input_encoding='typed-entities-v1').to('cuda:0').eval();m.load_state_dict(state['model'])
 records=[r for r in json.loads((BASE/'th11-ordinary-home-21train-6validation-v1.json').read_text())['eligible'] if r['split']=='train'][:4]
 hits=[]
 original=m.backbone.typed_encoder._inference_roots
 def cache_probe(roots):
  cache=getattr(m.backbone.typed_encoder,'_root_cache',{})
  if len(roots)>100:
   hits.append(dict(roots=len(roots),hits=sum(n.digest in cache for n in roots),cached=len(cache),kinds=dict(Counter(n.kind for n in roots))))
  return original(roots)
 m.backbone.typed_encoder._inference_roots=cache_probe
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env,ProcessRollouts(m.combat,env,workers=16,max_batch=64,wait_seconds=.003,packed_observations=True,packed_trajectories=True) as pool:
  futures=[];start=time.perf_counter()
  for i in range(int(os.environ.get("COC_PROFILE_CASES","64"))):
   rec=records[i//16];s,_=task_from_record(rec,1500000+i//16);s.update(policy_input_encoding='typed-entities-v1',policy_native_positions=True,policy_position_subdivisions=2,policy_wait_ticks=cfg['wait_ticks'])
   futures.append(pool.submit(s,cfg['fixed_attack']['profile'],cfg['fixed_attack']['plan'],version=0,layout_id=rec['entry']['id'],label='profile'))
  results=[f.result() for f in futures];report=dict(seconds=time.perf_counter()-start,sampler=pool.stats(),episodes=[e for e,_ in results],cache_samples=hits)
 (OUT/'sampling-profile.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('episodes','cache_samples')}),flush=True)
if __name__=='__main__':main()
