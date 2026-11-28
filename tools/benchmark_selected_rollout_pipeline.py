"""Frozen selected-policy sampling benchmark on original CPU battle engine."""
import argparse,hashlib,json,os,statistics,time
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.verify_idle_batching import clean
from training.layout_tasks import task_from_record
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import sample_plan
from training.process_rollout import ProcessRollouts

def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,nargs='+',default=[8,16,24,32]);p.add_argument('--device',default='cuda:0')
 p.add_argument('--output',type=Path,default=Path('runs/selected-rollout-throughput-20261117'))
 p.add_argument('--screen-only',action='store_true');p.add_argument('--screen-repeats',type=int,default=1)
 p.add_argument('--wait-seconds',type=float,default=.01);a=p.parse_args()
 if a.screen_repeats<1 or not a.workers or min(a.workers)<1 or a.wait_seconds<0:p.error('Invalid sampling settings')
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 root=Path('runs/layout-exploration-20261116');out=a.output;out.mkdir(parents=True,exist_ok=True)
 manifest=json.loads((root/'selected-policy.json').read_text());checkpoint=Path(manifest['checkpoint']);state=torch.load(checkpoint,map_location='cpu',weights_only=False)
 model=SharedSpatialPolicy(recurrent=True).to(a.device);model.load_state_dict(state['model']);model.eval();catalog=json.loads((root/'catalog.json').read_text())
 planned=[];results=[];reference=None;physical=0
 report=dict(pid=os.getpid(),started=time.time(),complete=False,stage='planning',checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),device=a.device,results=results,physical_battles=0,case_definitions=[],scope='One frozen selected GRU, original CPU engine, fixed training layouts/account inputs/plans/per-case action RNG. Native startup excluded. Worker stage is screening; wait stage paired ABCCBA. Not a training update or held-out evaluation. Worker stage timings are not repeated confirmation of optimal worker count.')
 def save():
  report['timestamp']=time.time();report['physical_battles']=physical;temp=out/'progress.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(out/'progress.json')
 save()
 for i in range(32):
  th=(5,8,10,12,14,16,17,18)[i%8];records=[r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th];record=records[(i//8)%len(records)];seed=118000+i
  torch.manual_seed(seed);scenario,profile=task_from_record(record,seed);plan,_=sample_plan(model.draft,scenario,profile,minimum_army_fraction=.95,minimum_spell_fraction=.9,require_heroes=True)
  rng=torch.cuda.get_rng_state(torch.device(a.device));planned.append((record,scenario,profile,plan,rng))
  report['case_definitions'].append(dict(layout_id=record['entry']['id'],townhall=th,seed=seed,plan=plan,profile=profile));save()
 def collect(pool,label,measured):
  nonlocal reference,physical
  before=pool.stats();start=time.perf_counter()
  pending=[pool.submit(s,profile,plan,version=state['version'],layout_id=record['entry']['id'],label=label,inference_rng_state=rng) for record,s,profile,plan,rng in planned]
  actual=[]
  for i,future in enumerate(pending):
   actual.append(future.result());physical+=1;report['completed_in_current_batch']=i+1;save()
  seconds=time.perf_counter()-start;after=pool.stats();episodes=[e for e,_ in actual];assert all(e['rejected_commands']==0 for e in episodes)
  signatures=[hashlib.sha256(json.dumps(dict(journal=clean(e['journal']),outcome=clean(e['outcome']),score=e['score']),sort_keys=True,separators=(',',':')).encode()).hexdigest() for e in episodes]
  if reference is None:reference=signatures
  if signatures!=reference:
   (out/'trajectory-mismatch.json').write_text(json.dumps(dict(stage=report['stage'],label=label,expected=reference,actual=signatures),indent=2));raise AssertionError('Frozen policy native trajectories changed across scheduling configurations')
  requests=after['inference_requests']-before['inference_requests'];batches=after['inference_batches']-before['inference_batches'];inference_seconds=after['inference_seconds']-before['inference_seconds']
  timings={}
  for e in episodes:
   for key,value in e['timings'].items():timings[key]=timings.get(key,0.)+value
  row=dict(stage=label,workers=pool.workers,wait_seconds=pool.wait_seconds,max_batch=pool.max_batch,cases=len(actual),seconds=seconds,battles_per_minute=len(actual)*60/seconds,decisions_per_second=sum(e['decisions'] for e in episodes)/seconds,inference_requests=requests,inference_batches=batches,mean_inference_batch=requests/max(1,batches),inference_seconds=inference_seconds,aggregate_worker_stage_seconds=timings,identical_native_trajectories=True,rejected_commands=0,signature_sha256=hashlib.sha256(json.dumps(signatures).encode()).hexdigest(),measured=measured)
  if measured:results.append(row)
  save();print(json.dumps(row),flush=True);return row
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  for workers in a.workers:
   report['stage']=f'workers_{workers}_warmup';report['completed_in_current_batch']=0;save()
   with ProcessRollouts(model.combat,env,workers=workers,max_batch=32,wait_seconds=a.wait_seconds,packed_observations=True) as pool:
    collect(pool,'warmup',False)
    for repeat in range(a.screen_repeats):
     report['stage']=f'workers_{workers}_measured_{repeat}';save();collect(pool,'worker_screen',True)
  worker_means={w:statistics.mean(r['seconds'] for r in results if r['workers']==w) for w in a.workers}
  selected=min(worker_means,key=worker_means.get);report['screen_selected_workers']=selected;report['worker_mean_seconds']=worker_means
  if a.screen_only:
   report.update(complete=True,stage='complete',production_runtime_changed=False,all_trajectories_identical=True);save();return
  report['stage']='wait_sweep_warmup';save()
  with ProcessRollouts(model.combat,env,workers=selected,max_batch=32,wait_seconds=.01,packed_observations=True) as pool:
   collect(pool,'warmup',False)
   for wait in (.01,.003,.001,.001,.003,.01):
    pool.wait_seconds=wait;report['stage']=f'wait_{wait}_measured';report['completed_in_current_batch']=0;save();collect(pool,'wait_confirmation',True)
 waits=[r for r in results if r['stage']=='wait_confirmation'];means={wait:statistics.mean(r['seconds'] for r in waits if r['wait_seconds']==wait) for wait in (.01,.003,.001)};best_wait=min(means,key=means.get)
 report.update(complete=True,stage='complete',wait_mean_seconds=means,recommended_wait_seconds=best_wait,wait_speedup_over_10ms=means[.01]/means[best_wait],production_runtime_changed=False,all_trajectories_identical=True);save();print(json.dumps({k:v for k,v in report.items() if k not in ('results','case_definitions')}),flush=True)
if __name__=='__main__':main()
