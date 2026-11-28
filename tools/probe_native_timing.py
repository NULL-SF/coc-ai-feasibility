"""Causal command-timing controls; unchanged original engine and real levels."""
import json,gzip,concurrent.futures,multiprocessing
from pathlib import Path
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
OUT=Path('runs/strategy-diagnosis-20261119')
def run_case(task):
 item,e=task;rows=[]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env:
  for mode in ('replay','spells+8s','abilities+8s','both+8s','replay-repeat'):
   commands=[]
   for interval in e['journal']:
    for original in interval['commands']:
     if original.get('result')!=0:continue
     c={k:original[k] for k in ('kind','data','x','y','source','slot') if k in original};step=original['clock']
     if mode in ('spells+8s','both+8s') and c['kind']=='spell':step+=500
     if mode in ('abilities+8s','both+8s') and c['kind']=='ability':step+=500
     commands.append((step,c))
   env.reset(item['scenario'],attack_options=e['profile'],army_plan=e['plan']);executed=[]
   while not env.frame['ended']:
    start=env.frame['step'];n=min(240,16000-start)
    if n<=0:raise RuntimeError('Native timing replay exceeded tick budget')
    actions=[dict(c,offset=clock-start) for clock,c in commands if start<=clock<start+n]
    # Keep native per-call action bound, retaining exact scheduled clocks.
    if len(actions)>100:
     n=max(1,n//2);actions=[dict(c,offset=clock-start) for clock,c in commands if start<=clock<start+n]
    b=env.advance(n,actions,endpoint_only=True);executed.extend(b['commands'])
   o=env.battle_outcome();rows.append(dict(layout_id=e['layout_id'],th=e['profile']['townhall_level'],mode=mode,stars=o['stars'],damage=o['destruction'],remaining=o['remaining_native'],source_stars=e['stars'],source_damage=e['damage'],rejected=sum(c['result']!=0 for c in executed),commands_executed=len(executed),commands_scheduled=len(commands)))
 return rows
def main():
 c=json.loads(Path('runs/layout-exploration-20261116/catalog.json').read_text());idx={r['entry']['id']:r for r in c['eligible']};tasks=[]
 with gzip.open(OUT/'paired-episodes.jsonl.gz','rt') as f:
  for line in f:
   r=json.loads(line)
   if r['plan_mode']=='policy' and r['combat_mode']=='policy' and r['repeat']==0:tasks.append((idx[r['layout_id']],r['episode']))
 rows=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
  for rr in pool.map(run_case,tasks):
   rows.extend(rr);(OUT/'timing-interventions.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rr),flush=True)
 (OUT/'timing-interventions-complete.json').write_text(json.dumps(dict(cases=len(tasks),battles=len(rows),delay_ticks=500,delay_seconds=8,scope='Original accepted command trace, fixed levels and army; only spell/ability clocks shifted. Baseline replay repeated to check reproducibility. Per-case diagnostic, not an expert timing oracle.'),indent=2))
if __name__=='__main__':main()
