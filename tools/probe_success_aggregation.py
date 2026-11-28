"""Test trajectory coverage before another architecture change.

Same four original TRAIN maps and fixed armies. Compare continued fitting of
one success per map against fitting four newly collected on-policy successes
per map. No validation trajectory is used in collection or optimization.
"""
import json,pickle,torch
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
from tools.probe_real_layout_learning import OUT,fit

def collect(selected,state):
 model=SharedSpatialPolicy().to('cuda:0');model.load_state_dict(state['model']);groups={r['case']['th']:[] for r in selected};records=[]
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pool=stack.enter_context(ProcessRollouts(model.combat,env,workers=12,packed_observations=True,max_batch=32,wait_seconds=.003))
  for round_index in range(3):
   jobs=[]
   for row in selected:
    c=row['case']
    if len(groups[c['th']])>=4:continue
    for repeat in range(16):
     seed=3300000+round_index*100000+c['th']*100+repeat;rng=torch.Generator(device='cuda:0').manual_seed(seed).get_state()
     f=pool.submit(c['scenario'],c['profile'],c['plan'],version=0,layout_id=c['train_id'],label='on-policy-success-collection',inference_rng_state=rng);jobs.append((c,seed,f))
   for c,seed,f in jobs:
    e,steps=f.result();r=dict(th=c['th'],seed=seed,**{k:e[k] for k in ('layout_id','stars','damage','remaining','score')});records.append(r)
    if e['stars']==3:groups[c['th']].append(dict(case=c,episode=e,steps=steps,selection=r))
    (OUT/'aggregation-search.json').write_text(json.dumps(records,indent=2));print('collect',json.dumps(r),flush=True)
   if all(len(v)>=4 for v in groups.values()):break
 if any(len(v)<4 for v in groups.values()):raise RuntimeError('Not enough demonstrated successes for balanced aggregation; inspect collection before further fitting')
 result=[r for old in selected for r in groups[old['case']['th']][:4]]
 with (OUT/'aggregated-teachers.pkl').open('wb') as f:pickle.dump(result,f)
 return result


def evaluate(selected):
 rows=[]
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));jobs=[]
  for name in ('single-success-control','aggregated-success'):
   model=SharedSpatialPolicy().to('cuda:0');model.load_state_dict(torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=False)['model']);pool=stack.enter_context(ProcessRollouts(model.combat,env,workers=6,packed_observations=True,max_batch=32,wait_seconds=.003))
   for row in selected:
    c=row['case']
    for split in ('train','heldout'):
     for repeat in range(4):
      rng=torch.Generator(device='cuda:0').manual_seed(c['th']*10000+100+repeat).get_state()
      f=pool.submit(c['scenario'] if split=='train' else c['heldout_scenario'],c['profile'],c['plan'],version=0,layout_id=c['train_id'] if split=='train' else c['heldout_id'],label='aggregation-evaluation',inference_rng_state=rng);jobs.append((name,c,split,repeat,f))
  for name,c,split,repeat,f in jobs:
   e,_=f.result();r=dict(model=name,split=split,repeat=repeat,th=c['th'],**{k:e[k] for k in ('layout_id','stars','damage','remaining','score','rejected_commands')});rows.append(r);(OUT/'aggregation-evaluation.json').write_text(json.dumps(rows,indent=2));print('eval',json.dumps(r),flush=True)
 summary=[]
 for name in ('single-success-control','aggregated-success'):
  for split in ('train','heldout'):
   rr=[r for r in rows if r['model']==name and r['split']==split];summary.append(dict(model=name,split=split,cases=len(rr),stars=sum(r['stars'] for r in rr)/len(rr),damage=sum(r['damage'] for r in rr)/len(rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr)))
 (OUT/'aggregation-summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)

def main():
 torch.set_num_threads(1);selected=pickle.load((OUT/'teachers.pkl').open('rb'));state=torch.load(OUT/'continued-full.pt',map_location='cpu',weights_only=False)
 (OUT/'aggregation-protocol.json').write_text(json.dumps(dict(hypothesis='A lower loss on one successful trajectory per map did not yield stable autonomous play, and a resource-interaction head did not help heldout battles. Increase coverage of successful on-policy states before attributing a capacity ceiling.',source='continued-full.pt at 360 teacher passes',collection='16 sampled native rollouts per TRAIN map, up to three rounds only for maps with fewer than four successes; choose first four demonstrated three-star traces by fixed seed order, not best time',control='Original one-success-per-map dataset repeated four times to match 16 trajectories',treatment='Four newly collected on-policy successful trajectories per map, 16 total',fixed='Unchanged original shared backbone/action heads, native engine, armies, account levels, LR 1e-4, 60 full-batch passes, and evaluation seeds',evaluation='Fresh single-rollout performance on 4 train and 4 disjoint validation maps, four combat samples each; test split not used in this probe',decision='If coverage improves autonomous/native heldout performance, strengthen trajectory learning before architecture expansion. If not, inspect multimodal strategy representation and corrective-state learning. No architecture or production promotion from lower cloning loss alone.'),indent=2))
 diverse=collect(selected,state);control=[r for r in selected for _ in range(4)]
 with ThreadPoolExecutor(max_workers=2) as executor:
  jobs=[executor.submit(fit,control,state,'single-success-control','cuda:2',epochs=60),executor.submit(fit,diverse,state,'aggregated-success','cuda:3',epochs=60)]
  for f in jobs:f.result()
 evaluate(selected)
if __name__=='__main__':main()
