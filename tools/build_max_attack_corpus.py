"""Recover broader TRAIN strategy evidence from existing experience.

Mine original saved training battles, never validation/test. Select up to two
strong, distinct programs per training layout. Re-run the best under max levels;
try its alternative if needed. All actor states and scores are freshly native.
"""
import argparse,gzip,hashlib,json,pickle,time,zlib,multiprocessing
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from training.layout_tasks import attack_profile,ATTACK_POLICY
from training.layout_rollout import episode
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
ROOT=Path('runs/attack-model-research-20261119-max');OUT=ROOT/'corpus427';RUNS=['long-gru','reward-D-20261119','reward-D-full-validation-20261119']
def save(path,value):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)
def rows(path):
 compressed=path.read_bytes();parts=[];complete=True
 while compressed:
  decoder=zlib.decompressobj(16+zlib.MAX_WBITS);parts.append(decoder.decompress(compressed));complete=complete and decoder.eof;compressed=decoder.unused_data
 raw=b''.join(parts)
 for line in raw.splitlines():
  try:yield json.loads(line)
  except json.JSONDecodeError:
   if raw.endswith(line):continue
   raise

def rank(e):return (e['stars'],e['damage'],e['remaining'] if e['stars']==3 else 0)
def strategy_key(e):
 first=next((c for j in e['journal'] for c in j['commands'] if c.get('kind')=='troop'),{})
 return json.dumps(dict(plan=e['plan'],entry=[round(first.get('x',0)/6),round(first.get('y',0)/6)]),sort_keys=True)

def mine():
 catalog=json.loads((ROOT/'catalog-max.json').read_text());train=[r for r in catalog['eligible'] if r['split']=='train'];lookup={r['entry']['id']:r for r in train};selected={};source_stats=[]
 for name in RUNS:
  path=Path('runs/layout-exploration-20261116')/name/'episodes.jsonl.gz';n=0
  for e in rows(path):
   if e.get('label')!='train':continue
   ident=e['layout_id'];assert ident in lookup;n+=1;candidate=dict(episode=e,source_run=name,source_version=e['version']);existing=selected.setdefault(ident,[]);key=strategy_key(e)
   for i,old in enumerate(existing):
    if strategy_key(old['episode'])==key:
     if rank(e)>rank(old['episode']):existing[i]=candidate
     break
   else:existing.append(candidate)
   existing.sort(key=lambda r:rank(r['episode']),reverse=True);del existing[2:]
  source_stats.append(dict(run=name,complete_train_records=n,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 tasks=[];coverage=[]
 for i,item in enumerate(train):
  candidates=selected.get(item['entry']['id'],[]);case=dict(index=i,entry=item['entry'],family=item['family'],split='train',scenario=item['scenario'],profile=attack_profile(item['entry']['townhall']))
  tasks.append(dict(case=case,candidates=candidates));coverage.append(dict(index=i,layout_id=item['entry']['id'],th=item['entry']['townhall'],programs=len(candidates),best_recorded_stars=candidates[0]['episode']['stars'] if candidates else None))
 with gzip.open(OUT/'programs.pkl.gz','wb',compresslevel=2) as f:pickle.dump(tasks,f,protocol=pickle.HIGHEST_PROTOCOL)
 manifest=dict(attack_policy=ATTACK_POLICY,training_layouts=len(train),source_stats=source_stats,layouts_with_recorded_three_star=sum(r['best_recorded_stars']==3 for r in coverage),coverage=coverage,scope='Historical TRAIN program evidence only; not fresh maximum-level reachability or student performance.',protocol='Best native stars/damage/time candidate per layout, then one distinct army/entry program if the first freshly rerun program fails three stars. No validation/test trajectories. All427 maps stay in coverage, including cases without a known win. Old recorded levels/states are not relabelled.')
 save(OUT/'manifest.json',manifest);print('MINED',json.dumps({k:v for k,v in manifest.items() if k!='coverage'}),flush=True);return tasks

class JournalActor:
 def __init__(self,e):
  self.schedule={};self.misses=Counter()
  for j in e['journal']:
   if j.get('forced'):continue
   commands=j['commands'];wanted=commands[0] if commands else dict(kind='wait',data=0);self.schedule[j['step']]=(wanted,j['action'])
 def act(self,obs,hidden=None):
  clock=round(float(obs['global'][2])*180/.016);entry=self.schedule.get(clock);action=dict(resource=0,count_index=0)
  if entry:
   wanted,old=entry;found=False
   for i,r in enumerate(obs['resources']):
    kind_matches=r['kind']==wanted['kind'] or (r['kind']=='siege' and wanted['kind']=='troop')
    if not kind_matches or (r['type_id'],r.get('source','army'))!=(wanted.get('data',0),wanted.get('source','army')):continue
    found=True
    if not r['count_mask'][old['count_index']]:self.misses['count_unavailable']+=1;break
    if r['spatial'] and not r['position_mask'].flat[old['cell']]:self.misses['cell_unavailable']+=1;break
    action=dict(old,resource=i);break
   if not found:self.misses['resource_unavailable']+=1
  return action,0.,0.,None

def replay(task):
 c=task['case'];trials=[];best=None
 if not task['candidates']:return dict(index=c['index'],layout_id=c['entry']['id'],th=c['profile']['townhall_level'],stars=None,trials=[],state='no_historical_program')
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  for candidate in task['candidates']:
   actor=JournalActor(candidate['episode']);e,steps=episode(env,c['scenario'],c['profile'],candidate['episode']['plan'],actor,version=0,layout_id=c['entry']['id'],label='max-corpus-native-program-preparation');trial=dict(source_run=candidate['source_run'],source_version=candidate['source_version'],old_stars=candidate['episode']['stars'],stars=e['stars'],damage=e['damage'],decisions=e['decisions'],rejected_commands=e['rejected_commands'],substitution_misses=dict(actor.misses));trials.append(trial)
   if best is None or rank(e)>rank(best['episode']):best=dict(case=c,episode=e,steps=steps,selection=trial)
   if e['stars']==3:break
 path=OUT/f"teacher-{c['index']:03d}.pkl.gz";tmp=path.with_suffix('.tmp')
 with gzip.open(tmp,'wb',compresslevel=2) as f:pickle.dump(best,f,protocol=pickle.HIGHEST_PROTOCOL)
 tmp.replace(path);return dict(index=c['index'],layout_id=c['entry']['id'],th=c['profile']['townhall_level'],stars=best['episode']['stars'],damage=best['episode']['damage'],trials=trials,state='native_checked')

def main():
 p=argparse.ArgumentParser();p.add_argument('--mine-only',action='store_true');p.add_argument('--workers',type=int,default=8);a=p.parse_args();OUT.mkdir(exist_ok=True)
 if (OUT/'programs.pkl.gz').exists():
  with gzip.open(OUT/'programs.pkl.gz','rb') as f:tasks=pickle.load(f)
 else:tasks=mine()
 if a.mine_only:return
 completed=json.loads((OUT/'results.json').read_text()) if (OUT/'results.json').exists() else [];done={r['index'] for r in completed};pending_tasks=[t for t in tasks if t['case']['index'] not in done];began=time.monotonic()
 with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
  pending={pool.submit(replay,task):task['case']['index'] for task in pending_tasks}
  for f in as_completed(pending):
   row=f.result();completed.append(row);save(OUT/'results.json',completed);save(OUT/'progress.json',dict(state='replaying-max-level-training-programs',completed=len(completed),total=len(tasks),fresh_three_star_maps=sum(r['stars']==3 for r in completed),native_trials=sum(len(r['trials']) for r in completed),elapsed_seconds=time.monotonic()-began));print(json.dumps(row),flush=True)
 result=dict(state='complete',attack_policy=ATTACK_POLICY,maps=len(tasks),fresh_three_star_maps=sum(r['stars']==3 for r in completed),native_trials=sum(len(r['trials']) for r in completed),scope='Fresh TRAIN program evidence and learning states, not a student-policy success rate. Unsuccessful/unavailable maps remain in coverage. Native rules and source defender levels unchanged.',by_th=[dict(th=th,maps=sum(r['th']==th for r in completed),fresh_three_star=sum(r['th']==th and r['stars']==3 for r in completed)) for th in range(1,19)]);save(OUT/'summary.json',result);save(OUT/'progress.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
