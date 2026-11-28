"""Paired old/new policy timing, output checks and original-CPU sampler benchmark."""
import hashlib,importlib.util,json,statistics,time
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from training.layout_rollout import episode
from training.process_rollout import ProcessRollouts
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
OUT=ROOT/'inference-speed-fix'
def main():
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 spec=importlib.util.spec_from_file_location('training.speed_fix_legacy',OUT/'spatial_models_before.py');legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
 source=ROOT/'th11-complete-multi-wait/best.pt';state=torch.load(source,map_location='cpu',weights_only=False)
 models={name:cls(recurrent=True).to('cuda:0').eval() for name,cls in [('before',legacy.SharedSpatialPolicy),('after',SharedSpatialPolicy)]}
 for m in models.values():m.load_state_dict(state['model'])
 fixed=state['config']['fixed_attack'];entries=[x for x in json.loads((ROOT/'th11-complete-catalog.json').read_text())['eligible'] if x['split']=='train'];tasks=[]
 for i in range(64):
  item=entries[i%len(entries)];s,_=task_from_record(item,510000+i);s['policy_wait_ticks']=state['config']['wait_ticks'];tasks.append((s,item['entry']['id'],torch.Generator(device='cuda:0').manual_seed(520000+i).get_state()))
 report=dict(state='running',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),version=state['version'],scope='Same frozen checkpoint, TRAIN tasks, complete fixed army, action RNG; original CPU physics unchanged; no training jobs in background; warm startup excluded.',policy_timings=[],sampling=[],parity={})
 def save():
  p=OUT/'report.tmp';p.write_text(json.dumps(report,indent=2));p.replace(OUT/'report.json')
 def collect(pool,subset):
  before=pool.stats();t=time.perf_counter();fs=[pool.submit(s,fixed['profile'],fixed['plan'],version=state['version'],layout_id=i,label='speed-fix',inference_rng_state=r) for s,i,r in subset];results=[f.result() for f in fs];dt=time.perf_counter()-t;after=pool.stats()
  return dict(seconds=dt,battles_per_minute=60*len(subset)/dt,inference_seconds=after['inference_seconds']-before['inference_seconds'],mean_inference_batch=(after['inference_requests']-before['inference_requests'])/max(1,after['inference_batches']-before['inference_batches']),rejected_commands=sum(e['rejected_commands'] for e,_ in results),decisions=sum(e['decisions'] for e,_ in results))
 save()
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True,max_resident_episodes=96) as env:
  obs=torch.load(OUT/'observations.pt',weights_only=False) if (OUT/'observations.pt').exists() else []
  if not obs:
   for s,ident,_ in tasks[:2]:
    e,steps=episode(env,s,fixed['profile'],fixed['plan'],models['before'].combat,version=state['version'],layout_id=ident,label='speed-fix-observations');assert not e['rejected_commands'];obs.extend(x['observation'] for x in steps)
   torch.save(obs,OUT/'observations.pt')
  mismatches=0;maxerr=0.;hiddenerr=0.
  for size in [1,5,16,32]:
   batch=[obs[i%len(obs)] for i in range(size)]
   outputs={}
   for name,m in models.items():
    for _ in range(5):m.combat.act_batch(batch,greedy=True)
    times=[]
    for _ in range(30):
     torch.cuda.synchronize();t=time.perf_counter();m.combat.act_batch(batch,greedy=True);torch.cuda.synchronize();times.append(time.perf_counter()-t)
    report['policy_timings'].append(dict(mode=name,batch=size,median_seconds=statistics.median(times)));save()
    outputs[name]=m.combat.act_batch(batch,generators=[torch.Generator(device='cuda:0').manual_seed(530000+i) for i in range(size)])
   for a,b in zip(outputs['before'],outputs['after']):
    mismatches+=a[0]!=b[0];maxerr=max(maxerr,abs(a[1]-b[1]),abs(a[2]-b[2]));hiddenerr=max(hiddenerr,float((a[3]-b[3]).abs().max()))
  report['parity']=dict(cases=54,action_mismatches=mismatches,max_logp_or_value_error=maxerr,max_hidden_error=hiddenerr);assert mismatches==0 and maxerr<1e-3 and hiddenerr<1e-4;save()
  for packed in [False,True]:
   with ProcessRollouts(models['before' if not packed else 'after'].combat,env,workers=32,max_batch=32,wait_seconds=.003,packed_observations=True,packed_trajectories=packed) as pool:
    for name in (['before','after','after','before'] if not packed else ['after','after']):
     pool.model=models[name].combat
     collect(pool,tasks[:32])  # Warm each model in its actual inference thread.
     row=dict(mode=name,packed_trajectories=packed,**collect(pool,tasks));assert not row['rejected_commands'];report['sampling'].append(row);save();print(json.dumps(row),flush=True)
 report['state']='complete';report['sampling_median_seconds']={n:statistics.median(r['seconds'] for r in report['sampling'] if r['mode']==n and not r['packed_trajectories']) for n in models};report['sampling_speedup']=report['sampling_median_seconds']['before']/report['sampling_median_seconds']['after'];report['packed_seconds']=statistics.median(r['seconds'] for r in report['sampling'] if r['packed_trajectories']);report['total_speedup']=report['sampling_median_seconds']['before']/report['packed_seconds'];save();print(json.dumps(report),flush=True)
if __name__=='__main__':main()
