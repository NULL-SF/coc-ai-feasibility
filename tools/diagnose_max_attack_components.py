"""Separate army prior from battle control under the new max-offense regime."""
import json,time
from pathlib import Path
from collections import defaultdict
from contextlib import ExitStack
from concurrent.futures import as_completed
import torch
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from tools.diagnose_strategy_stages import ControlActor,template_plan
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
OUT=Path('runs/attack-model-research-20261119-max')
def save(path,value):
 t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(value,ensure_ascii=False,indent=2));t.replace(path)
def main():
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;source='runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt';model=SharedSpatialPolicy().to('cuda:0');model.load_state_dict(torch.load(source,map_location='cpu',weights_only=False)['model']);allcases=json.loads((OUT/'full-validation-cases.json').read_text());cases=[]
 for th in (6,8,9,10,11,12,13,14,15,16,17,18):
  case=max([c for c in allcases if c['th']==th],key=lambda c:sum(b['data']!=1000010 for b in c['scenario']['layout']['buildings']));case=dict(case);case['template']=template_plan(case['scenario'],case['profile']);cases.append(case)
 save(OUT/'max-components-protocol.json',dict(hypothesis='Under full attack levels, distinguish formation-independent army priors from actual tactical control. Policy concentration and short opening decision chains suggest a local strategy optimum rather than demonstrated global capacity saturation.',cases=cases,arms=['learned/policy','learned/random','template/policy','template/template'],repetitions=3,selection='One most-building-complex validation case at each listed TH, chosen before outcomes; fixed common max account and same army within combat comparisons',scope='144 fixed-army native battles. Simple dragon/giant template is a control, not an expert upper bound. Repeats estimate action stochasticity, not separate training-seed experiments. No validation trajectory enters training.'))
 rows=[];began=time.monotonic()
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pools={mode:stack.enter_context(ProcessRollouts(ControlActor(model.combat,mode),env,workers=4,packed_observations=False,max_batch=32,wait_seconds=.003)) for mode in ('policy','random','template')};pending={}
  for case in cases:
   for army,combat in [('learned','policy'),('learned','random'),('template','policy'),('template','template')]:
    for repeat in range(3):
     rng=torch.Generator(device='cuda:0').manual_seed(820000+case['th']*100+repeat).get_state();f=pools[combat].submit(case['scenario'],case['profile'],case['plan'] if army=='learned' else case['template'],version=0,layout_id=case['layout_id'],label='max-component-control',inference_rng_state=rng);pending[f]=(case,army,combat,repeat)
  for f in as_completed(pending):
   case,army,combat,repeat=pending[f];e,_=f.result();row=dict(layout_id=case['layout_id'],th=case['th'],army=army,combat=combat,repeat=repeat,**{k:e[k] for k in ('stars','damage','decisions','rejected_commands','action_counts')});rows.append(row);save(OUT/'max-components-results.json',rows);save(OUT/'max-components-progress.json',dict(state='running',completed=len(rows),total=len(pending),elapsed_seconds=time.monotonic()-began));print(json.dumps(row),flush=True)
 groups=defaultdict(list)
 for row in rows:groups[(row['army'],row['combat'])].append(row)
 summary=[dict(army=a,combat=c,cases=len(rr),mean_stars=sum(r['stars'] for r in rr)/len(rr),mean_damage=sum(r['damage'] for r in rr)/len(rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr)) for (a,c),rr in sorted(groups.items())]
 lookup={(r['layout_id'],r['army'],r['combat'],r['repeat']):r for r in rows};diffs=[]
 for c in cases:
  for repeat in range(3):diffs.append(lookup[(c['layout_id'],'learned','policy',repeat)]['stars']-lookup[(c['layout_id'],'learned','random',repeat)]['stars'])
 result=dict(state='complete',arms=summary,policy_vs_random_same_army=dict(wins=sum(d>0 for d in diffs),ties=diffs.count(0),losses=sum(d<0 for d in diffs),mean_star_delta=sum(diffs)/len(diffs)),elapsed_seconds=time.monotonic()-began);save(OUT/'max-components-summary.json',result);save(OUT/'max-components-progress.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
