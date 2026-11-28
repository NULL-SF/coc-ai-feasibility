"""Re-execute identical native command schedules with legal long WAIT actions."""
import json,time,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record
from training.layout_rollout import episode
from training.observation_transport import inference_observation
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');OUT=ROOT/'tactical-control-study'
class ScheduledReference:
 def __init__(self,steps):
  self.schedule=[];self.executed=0
  for s in steps:
   o=s['observation'];a=s['action'];r=o['resources'][a['resource']]
   if r['kind']!='wait':self.schedule.append((round(float(o['global'][2])*180/.016),r,a))
 def act(self,o,hidden=None,**kw):
  clock=round(float(o['global'][2])*180/.016)
  if self.executed<len(self.schedule):
   target,r,a=self.schedule[self.executed]
   if clock>target:raise RuntimeError(f'Reference command missed: {clock}>{target}')
   if clock==target:
    candidates=[i for i,x in enumerate(o['resources']) if (x['kind'],x['type_id'],x.get('source'))==(r['kind'],r['type_id'],r.get('source'))]
    if len(candidates)!=1:raise RuntimeError('Reference resource is not uniquely available')
    self.executed+=1;return dict(a,resource=candidates[0]),0.,0.,None
   gap=target-clock
  else:gap=8
  waits=[(i,r) for i,r in enumerate(o['resources']) if r['kind']=='wait' and r.get('wait_ticks',8)<=gap]
  i,_=max(waits,key=lambda ir:ir[1].get('wait_ticks',8))
  return dict(resource=i,count_index=0),0.,0.,None

def commands(e):
 return [dict(step=j['step'],command={k:v for k,v in c.items() if k!='pointer'}) for j in e['journal'] for c in j['commands']]

def worker(job):
 index,item=job;torch.set_num_threads(1);source=torch.load(OUT/'corpus-raw'/f'case-{index:03d}.pt',map_location='cpu',weights_only=False);old=source['episode'];s,_=task_from_record(item,710000+index);s['policy_wait_ticks']=[8,16,32,64,128,256,512,1024,2048];actor=ScheduledReference(source['steps'])
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env:
  e,steps=episode(env,s,old['profile'],old['plan'],actor,version=0,layout_id=item['entry']['id'],label='train-tactical-reference-compressed')
 assert e['rejected_commands']==0 and actor.executed==len(actor.schedule)
 identical=commands(old)==commands(e)
 if not identical:raise RuntimeError(f'Native command schedule changed on case{index}')
 for step in steps:step['observation']=inference_observation(step['observation'])
 torch.save(dict(source,steps=steps,episode=e),OUT/'corpus'/f'case-{index:03d}.pt')
 return dict(index=index,layout_id=item['entry']['id'],old_decisions=len(source['steps']),new_decisions=len(steps),old_stars=old['stars'],new_stars=e['stars'],old_damage=old['damage'],new_damage=e['damage'],old_remaining=old['remaining'],new_remaining=e['remaining'],commands_identical=identical)
def main():
 (OUT/'corpus').rename(OUT/'corpus-raw');(OUT/'corpus').mkdir();records=[r for r in json.loads((ROOT/'th11-complete-catalog.json').read_text())['eligible'] if r['split']=='train'];rows=[];start=time.monotonic()
 with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
  for f in as_completed([pool.submit(worker,(i,item)) for i,item in enumerate(records)]):
   rows.append(f.result());(OUT/'compression-progress.json').write_text(json.dumps(dict(completed=len(rows),total=35)))
 report=dict(state='complete',scope='Original CPU native replay. Only repeated WAIT decisions replaced by sums of supported long-WAIT durations. Every original native command and its exact tick retained; all observations freshly built. TRAIN only.',cases=len(rows),old_decisions=sum(r['old_decisions'] for r in rows),new_decisions=sum(r['new_decisions'] for r in rows),identical_outcomes=sum((r['old_stars'],r['old_damage'],r['old_remaining'])==(r['new_stars'],r['new_damage'],r['new_remaining']) for r in rows),rows=rows,seconds=time.monotonic()-start);(OUT/'compression-report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
