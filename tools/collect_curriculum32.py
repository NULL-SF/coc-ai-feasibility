"""Broaden native teacher evidence before selecting a larger architecture.

Training layouts only, unchanged raw layouts and input levels. Preserve every
trial outcome and winning native traces; no best-of-search score is reported as
student-policy performance.
"""
import json,pickle,gzip,random,time,hashlib
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import as_completed
import torch
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import sample_plan
from training.layout_tasks import task_from_record
from training.process_rollout import ProcessRollouts
from tools.diagnose_strategy_stages import ControlActor,template_plan
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
ROOT=Path('runs/strategy-diagnosis-20261119');OUT=ROOT/'curriculum32';SOURCE=Path('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt')

def save(path,value):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)

def plan_key(plan):
 value=dict(plan)
 for group in ('army','spells','heroes','reinforcements'):value[group]=sorted(value[group],key=lambda r:r['type_id'])
 value['equipment']=sorted(value['equipment'],key=lambda r:r['hero_type_id'])
 return json.dumps(value,sort_keys=True)

def rank(e):return (e['stars'],e['damage'],e['remaining'] if e['stars']==3 else 0)

def write_teacher(index,value):
 path=OUT/f'teacher-{index:02d}.pkl.gz';temp=path.with_suffix('.tmp')
 with gzip.open(temp,'wb',compresslevel=2) as f:pickle.dump(value,f,protocol=pickle.HIGHEST_PROTOCOL)
 temp.replace(path)

def main():
 OUT.mkdir(exist_ok=True);torch.set_num_threads(1);catalog_path=Path('runs/layout-exploration-20261116/catalog.json');catalog=json.loads(catalog_path.read_text());train=[r for r in catalog['eligible'] if r['split']=='train'];lookup={r['entry']['id']:r for r in train};known=pickle.load((ROOT/'real-layout-fit/teachers.pkl').open('rb'));chosen=[];families=set();known_by_id={r['case']['train_id']:r for r in known}
 def add(item):
  if item['family'] in families:return False
  chosen.append(item);families.add(item['family']);return True
 for r in known:add(lookup[r['case']['train_id']])
 for th in range(1,19):
  options=sorted([r for r in train if r['entry']['townhall']==th],key=lambda r:(-sum(b['data']!=1000010 for b in r['scenario']['layout']['buildings']),r['entry']['id']))
  for item in options:
   if add(item):break
 # Expand harder high-TH geometry while retaining a cross-TH curriculum.
 for th in [18,17,16,15,14,13,12,11,10,9]*10:
  if len(chosen)>=32:break
  options=sorted([r for r in train if r['entry']['townhall']==th],key=lambda r:(-sum(b['data']!=1000010 for b in r['scenario']['layout']['buildings']),r['entry']['id']))
  for item in options:
   if add(item):break
 if len(chosen)!=32:raise RuntimeError('Could not construct 32 unique training families')
 state=torch.load(SOURCE,map_location='cpu',weights_only=False);model=SharedSpatialPolicy().to('cuda:0');model.load_state_dict(state['model']);cases=[];best={}
 for i,item in enumerate(chosen):
  ident=item['entry']['id'];old=known_by_id.get(ident);seed=220000+item['entry']['townhall'] if old else 420000+i
  scenario,profile=task_from_record(item,seed)
  if old:
   assert scenario==old['case']['scenario'] and profile==old['case']['profile']
  plans=[];keys=set()
  for j in range(2):
   torch.manual_seed(seed+j*100000);random.seed(seed+j*100000)
   plan=old['case']['plan'] if old and j==0 else sample_plan(model.draft,scenario,profile)[0]
   key=plan_key(plan)
   if key not in keys:plans.append(dict(tag=f'learned-{j}',plan=plan,kind='learned'));keys.add(key)
  plan=template_plan(scenario,profile);key=plan_key(plan)
  if key not in keys:plans.append(dict(tag='simple-air-or-giant-control',plan=plan,kind='template'));keys.add(key)
  case=dict(index=i,entry=item['entry'],family=item['family'],split='train',scenario=scenario,profile=profile,input_seed=seed,plans=plans);cases.append(case)
  if old:
   best[i]=dict(case=case,episode=old['episode'],steps=old['steps'],selection=dict(origin='previous-validated-native-three-star-teacher'));write_teacher(i,best[i])
 manifest=dict(goal='Broaden training geometry and independently verified winning-program coverage before architecture promotion',source=str(SOURCE),source_version=state['version'],source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),catalog_sha256=hashlib.sha256(catalog_path.read_bytes()).hexdigest(),cases=cases,unique_families=len(families),native_rules='Original CPU engine, unchanged input layout levels and configured account levels; original rate limits and WAIT',sampling='Up to two distinct learned army plans plus one simple tactical control per map; four native combat trials per plan (two policy plus two random for learned plans, two policy plus two tactical for template). Duplicate compositions/gear plans removed.',selection='Native stars first, then destruction, then remaining time only for three stars; retain all trial outcomes and best full visible-state trace per map',limits='A teacher search establishes demonstrated reachable outcomes, not student success or an upper bound. Hard maps remain in the manifest even when no sampled three-star strategy is found. No validation/test map is used as a teacher.')
 save(OUT/'manifest.json',manifest);rows=[];began=time.monotonic()
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pools={mode:stack.enter_context(ProcessRollouts(ControlActor(model.combat,mode),env,workers=6,packed_observations=False,max_batch=32,wait_seconds=.003)) for mode in ('policy','random','template')};pending={}
  for case in cases:
   for candidate_index,candidate in enumerate(case['plans']):
    modes=('policy','random') if candidate['kind']=='learned' else ('policy','template')
    for mode in modes:
     for repeat in range(2):
      seed=5200000+case['index']*1000+candidate_index*100+('policy','random','template').index(mode)*10+repeat;rng=torch.Generator(device='cuda:0').manual_seed(seed).get_state()
      future=pools[mode].submit(case['scenario'],case['profile'],candidate['plan'],version=state['version'],layout_id=case['entry']['id'],label='curriculum-teacher-search',inference_rng_state=rng);pending[future]=(case,candidate,mode,repeat,seed)
  total=len(pending)
  for future in as_completed(pending):
   case,candidate,mode,repeat,seed=pending.pop(future)
   try:
    e,steps=future.result();row=dict(index=case['index'],layout_id=case['entry']['id'],th=case['profile']['townhall_level'],plan_tag=candidate['tag'],combat=mode,repeat=repeat,seed=seed,**{k:e[k] for k in ('stars','damage','remaining','score','rejected_commands')})
    old=best.get(case['index'])
    if old is None or rank(e)>rank(old['episode']):
     best[case['index']]=dict(case=case,episode=e,steps=steps,selection=row);write_teacher(case['index'],best[case['index']])
   except Exception as ex:row=dict(index=case['index'],layout_id=case['entry']['id'],plan_tag=candidate['tag'],combat=mode,error=str(ex))
   rows.append(row);print(json.dumps(row),flush=True)
   with (OUT/'trials.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   save(OUT/'progress.json',dict(state='collecting',completed=len(rows),total=total,maps_with_teacher=len(best),maps_with_demonstrated_three_star=sum(v['episode']['stars']==3 for v in best.values()),total_maps=32,elapsed_seconds=time.monotonic()-began))
 coverage=[dict(index=c['index'],layout_id=c['entry']['id'],th=c['profile']['townhall_level'],stars=best[c['index']]['episode']['stars'] if c['index'] in best else None,damage=best[c['index']]['episode']['damage'] if c['index'] in best else None) for c in cases]
 result=dict(state='teacher_coverage_audited',trials=len(rows),errors=sum('error' in r for r in rows),maps=len(cases),unique_families=len(families),maps_with_demonstrated_three_star=sum(r['stars']==3 for r in coverage),coverage=coverage,next_decision='Inspect where winning examples exist and where candidate strategies remain weak; do not interpret a sub-three-star teacher as a network capacity limit or promote small-set weights.')
 save(OUT/'summary.json',result);save(OUT/'progress.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
