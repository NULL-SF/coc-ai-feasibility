"""Re-observe candidate TRAIN programs under maximum attack levels.

Old states are never relabelled as max-level states. Each trace is rerun in the
native engine with legal action matching, and only fresh outcomes establish
reachability. This is teacher preparation, not neural-policy evaluation.
"""
import gzip,json,pickle,multiprocessing,time
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from training.layout_tasks import attack_profile,ATTACK_POLICY
from training.layout_rollout import episode
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
SOURCE=Path('runs/strategy-diagnosis-20261119/curriculum32');OUT=Path('runs/attack-model-research-20261119-max/teachers32')
class ProgramActor:
 def __init__(self,record):
  intervals=[j for j in record['episode']['journal'] if not j.get('forced')];assert len(intervals)==len(record['steps']);self.schedule={};self.mismatches=Counter()
  for interval,step in zip(intervals,record['steps']):
   r=step['observation']['resources'][step['action']['resource']];self.schedule[interval['step']]=(r,step['action'])
 def act(self,obs,hidden=None):
  clock=round(float(obs['global'][2])*180/.016);chosen=self.schedule.get(clock);action=dict(resource=0,count_index=0)
  if chosen:
   desired,old=chosen
   for i,r in enumerate(obs['resources']):
    if (r['kind'],r['type_id'],r.get('source'))!=(desired['kind'],desired['type_id'],desired.get('source')):continue
    if not r['count_mask'][old['count_index']]:self.mismatches['count_unavailable']+=1;break
    if r['spatial'] and not r['position_mask'].flat[old['cell']]:self.mismatches['cell_unavailable']+=1;break
    action=dict(old,resource=i);break
   else:self.mismatches['resource_unavailable']+=1
  return action,0.,0.,None

def run(path):
 with gzip.open(path,'rb') as f:record=pickle.load(f)
 case=record['case'];profile=attack_profile(case['profile']['townhall_level']);actor=ProgramActor(record)
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  e,steps=episode(env,case['scenario'],profile,record['episode']['plan'],actor,version=0,layout_id=case['entry']['id'],label='max-level-native-teacher-preparation')
 case=dict(case,profile=profile);output=dict(case=case,episode=e,steps=steps,selection=dict(method='Previous selected TRAIN action program rerun with actual max-level observations and current legal resources',source=str(path),source_stars=record['episode']['stars'],action_matching_mismatches=dict(actor.mismatches)))
 target=OUT/path.name;tmp=target.with_suffix('.tmp')
 with gzip.open(tmp,'wb',compresslevel=2) as f:pickle.dump(output,f,protocol=pickle.HIGHEST_PROTOCOL)
 tmp.replace(target)
 return dict(index=case['index'],layout_id=case['entry']['id'],th=profile['townhall_level'],source_stars=record['episode']['stars'],stars=e['stars'],damage=e['damage'],decisions=e['decisions'],rejected_commands=e['rejected_commands'],action_matching_mismatches=dict(actor.mismatches))
def main():
 OUT.mkdir(parents=True,exist_ok=True);rows=[];began=time.monotonic()
 with ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
  jobs=[pool.submit(run,p) for p in sorted(SOURCE.glob('teacher-*.pkl.gz'))]
  for f in as_completed(jobs):
   rows.append(f.result());(OUT/'results.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows[-1]),flush=True)
 result=dict(attack_policy=ATTACK_POLICY,maps=len(rows),three_star_maps=sum(r['stars']==3 for r in rows),elapsed_seconds=time.monotonic()-began,scope='Native teacher reachability and fresh max-level visible-state data only; not student performance. No validation examples.',results=rows);(OUT/'summary.json').write_text(json.dumps(result,indent=2));print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
