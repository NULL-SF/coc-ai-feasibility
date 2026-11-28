"""Brief sampler/batching follow-up under the two ongoing training jobs."""
import json,time,hashlib
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from training.process_rollout import ProcessRollouts
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');OUT=ROOT/'sampling-speed-2'
def main():
 OUT.mkdir(exist_ok=False);torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 source=ROOT/'th11-complete-multi-wait/latest.pt';snapshot=OUT/'frozen-policy.pt';snapshot.write_bytes(source.read_bytes());state=torch.load(snapshot,map_location='cpu',weights_only=False)
 model=SharedSpatialPolicy(recurrent=True).to('cuda:0');model.load_state_dict(state['model']);model.eval();fixed=state['config']['fixed_attack'];entries=[x for x in json.loads((ROOT/'th11-complete-catalog.json').read_text())['eligible'] if x['split']=='train'];tasks=[]
 for i in range(64):
  item=entries[i%len(entries)];s,_=task_from_record(item,320000+i);s['policy_wait_ticks']=state['config']['wait_ticks'];tasks.append((s,item['entry']['id'],torch.Generator(device='cuda:0').manual_seed(330000+i).get_state()))
 report=dict(state='running',source_version=state['version'],source_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),scope='Frozen same model, complete fixed army and64TRAIN tasks; background40worker training remains running. Startup excluded; screening only, deploy only clear gain and verify actual two-job throughput.',results=[])
 def save():
  report['updated']=time.time();p=OUT/'report.tmp';p.write_text(json.dumps(report,indent=2));p.replace(OUT/'report.json')
 def collect(pool,subset):
  before=pool.stats();start=time.monotonic();fs=[pool.submit(s,fixed['profile'],fixed['plan'],version=state['version'],layout_id=i,label='speed-screen',inference_rng_state=rng) for s,i,rng in subset];episodes=[f.result()[0] for f in fs];seconds=time.monotonic()-start;after=pool.stats();return dict(seconds=seconds,battles_per_minute=60*len(subset)/seconds,mean_inference_batch=(after['inference_requests']-before['inference_requests'])/max(1,after['inference_batches']-before['inference_batches']),rejected_commands=sum(e['rejected_commands'] for e in episodes),decisions=sum(e['decisions'] for e in episodes))
 save()
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True,max_resident_episodes=96) as env:
  for workers,waits in [(20,[.003,.01,.02,.003]),(32,[.003,.01])]:
   report['stage']=dict(workers=workers,warming=True);save()
   with ProcessRollouts(model.combat,env,workers=workers,max_batch=64,wait_seconds=.003,packed_observations=True) as pool:
    collect(pool,tasks[:workers])
    for wait in waits:
     pool.wait_seconds=wait;report['stage']=dict(workers=workers,wait_seconds=wait);save();row=dict(workers=workers,wait_seconds=wait,**collect(pool,tasks));assert row['rejected_commands']==0;report['results'].append(row);save();print(json.dumps(row),flush=True)
 report['state']='complete';report['selected']=max(report['results'],key=lambda r:r['battles_per_minute']);save()
if __name__=='__main__':main()
