"""Short frozen-policy throughput screening on current fixed-army TRAIN layouts."""
import json,time,hashlib
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from training.process_rollout import ProcessRollouts
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');OUT=ROOT/'sampling-speed';OUT.mkdir(exist_ok=True)
def main():
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 source=ROOT/'th11-complete-multi-wait/latest.pt';snapshot=OUT/'frozen-policy.pt';snapshot.write_bytes(source.read_bytes());state=torch.load(snapshot,map_location='cpu',weights_only=False)
 model=SharedSpatialPolicy(recurrent=True).to('cuda:0');model.load_state_dict(state['model']);model.eval()
 fixed=state['config']['fixed_attack'];catalog=json.loads((ROOT/'th11-complete-catalog.json').read_text());entries=[x for x in catalog['eligible'] if x['split']=='train'];tasks=[]
 for i in range(64):
  item=entries[i%len(entries)];scenario,_=task_from_record(item,220000+i);scenario['policy_wait_ticks']=state['config']['wait_ticks'];generator=torch.Generator(device='cuda:0').manual_seed(230000+i)
  tasks.append((scenario,item['entry']['id'],generator.get_state()))
 report=dict(state='running',device='cuda:0',source_version=state['version'],source_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),cases=64,scope='Fixed frozen model/complete army/varied TRAIN layouts and per-case action RNG; existing two training jobs remain running. Compare actual throughput, not engine accuracy.',results=[])
 def save():
  report['updated']=time.time();tmp=OUT/'report.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(OUT/'report.json')
 def collect(pool,tasks,label):
  before=pool.stats();start=time.monotonic();fs=[pool.submit(s,fixed['profile'],fixed['plan'],version=state['version'],layout_id=ident,label=label,inference_rng_state=rng) for s,ident,rng in tasks];episodes=[f.result()[0] for f in fs];seconds=time.monotonic()-start;after=pool.stats();requests=after['inference_requests']-before['inference_requests'];batches=after['inference_batches']-before['inference_batches'];return dict(seconds=seconds,battles_per_minute=60*len(episodes)/seconds,mean_inference_batch=requests/max(batches,1),rejected_commands=sum(x['rejected_commands'] for x in episodes),mean_decisions=sum(x['decisions'] for x in episodes)/len(episodes))
 save()
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True,max_resident_episodes=96) as env:
  for workers,wait in [(6,.003),(12,.003),(20,.003)]:
   report['stage']=dict(workers=workers,wait=wait);save()
   with ProcessRollouts(model.combat,env,workers=workers,max_batch=32,wait_seconds=wait,packed_observations=True) as pool:
    collect(pool,tasks[:workers],'speed-warmup')
    row=dict(workers=workers,wait_seconds=wait,**collect(pool,tasks,'speed-measure'));assert row['rejected_commands']==0;report['results'].append(row);save();print(json.dumps(row),flush=True)
 report['state']='complete';report['selected']=max(report['results'],key=lambda x:x['battles_per_minute']);save()
if __name__=='__main__':main()
