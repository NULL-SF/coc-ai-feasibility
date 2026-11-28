"""TRAIN-only timing intervention: stretch a fixed policy command schedule.

Same army, resource order, quantity and coordinates; only command timestamps
change. A positive result motivates temporal action design. A null result does
not exclude the value of adaptive timing. Original CPU engine unchanged.
"""
import json,gzip,copy,multiprocessing,time,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from tools.build_max_attack_corpus import JournalActor
from training.layout_tasks import task_from_record
from training.layout_rollout import episode
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
ROOT=Path('runs/attack-model-research-20261119-max');OUT=ROOT/'timing-intervention'
def save(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def stretch(e,scale):
 r=dict(e,journal=[dict(j,step=j['step']*scale) for j in e['journal'] if not j.get('forced')]);return r
def replay(task):
 c,e,scale=task;actor=JournalActor(stretch(e,scale));s,p=task_from_record(c,0)
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  result,_=episode(env,s,p,e['plan'],actor,version=0,layout_id=e['layout_id'],label='fixed-program-timing-intervention')
 return dict(layout_id=e['layout_id'],th=c['entry']['townhall'],scale=scale,source_stars=e['stars'],source_damage=e['damage'],stars=result['stars'],damage=result['damage'],decisions=result['decisions'],rejected_commands=result['rejected_commands'],substitution_misses=dict(actor.misses))
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);a=p.parse_args();OUT.mkdir(exist_ok=True)
 if (OUT/'protocol.json').exists():raise RuntimeError('Existing timing study; inspect before overwriting')
 catalog=json.loads((ROOT/'catalog-max.json').read_text());lookup={c['entry']['id']:c for c in catalog['eligible'] if c['split']=='train'};candidates={}
 with gzip.open(ROOT/'max-ppo/direct/episodes.jsonl.gz','rt') as f:
  for line in f:
   e=json.loads(line)
   if e['version']>0:break
   if e['label']=='train' and e['profile']['townhall_level']>=9:candidates.setdefault(e['layout_id'],e)
 selected=[]
 for th in range(9,19):
  rr=[e for ident,e in candidates.items() if lookup[ident]['entry']['townhall']==th];rr.sort(key=lambda e:(e['stars']==3,e['layout_id']));selected+=rr[:2]
 tasks=[(lookup[e['layout_id']],e,scale) for e in selected for scale in [1,4,16]]
 save(OUT/'protocol.json',dict(hypothesis='Observed policy command chains mostly finish within4-5seconds and WAIT lasts only8ticks. Test whether actual timing can improve attacks with no change to army, command identity/order/quantity or positions before developing another architecture.',cases=len(selected),split='TRAIN only',selection='Up to2 initial version0 TRAIN programs per TH9-18; prioritize failed programs then layout ID, before intervention outcomes.',scales=[1,4,16],scope='Program intervention, not policy performance.1x must reproduce stars/damage with zero substitution misses before interpreting the scaled schedules. Count unavailable resources/positions and command rejections. Null global schedule stretching does not rule out learned adaptive timing.',layouts=[e['layout_id'] for e in selected]))
 rows=[];began=time.monotonic()
 with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
  jobs=[pool.submit(replay,t) for t in tasks]
  for f in as_completed(jobs):
   rows.append(f.result());save(OUT/'results.json',rows);save(OUT/'progress.json',dict(state='running',completed=len(rows),total=len(jobs),elapsed_seconds=time.monotonic()-began))
 controls=[r for r in rows if r['scale']==1];faithful=all(r['stars']==r['source_stars'] and r['damage']==r['source_damage'] and not r['substitution_misses'] and not r['rejected_commands'] for r in controls)
 groups=[]
 for scale in [1,4,16]:
  rr=[r for r in rows if r['scale']==scale];groups.append(dict(scale=scale,cases=len(rr),three_star=sum(r['stars']==3 for r in rr),mean_stars=sum(r['stars'] for r in rr)/len(rr),mean_damage=sum(r['damage'] for r in rr)/len(rr),maps_with_misses=sum(bool(r['substitution_misses']) for r in rr)))
 result=dict(state='complete',baseline_program_reproduction_passed=faithful,results=groups,elapsed_seconds=time.monotonic()-began);save(OUT/'summary.json',result);save(OUT/'progress.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
