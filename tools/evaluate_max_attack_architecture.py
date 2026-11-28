"""Predeclared full-split max-offense check of one evidence-led decoder change.

Same source drafting policy, accounts, armies and private inference RNG per map
for all combat variants. Original CPU battles, independent GPU inference pools.
"""
import json,random,time,hashlib
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import as_completed
import torch
from torch import nn
from training.layout_tasks import task_from_record,ATTACK_POLICY
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import sample_plan
from training.process_rollout import ProcessRollouts
from tools.probe_existing_head_fit import Actor
from tools.evaluate_curriculum_cell import ResidualQuery
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle,validate_army_plan
OUT=Path('runs/attack-model-research-20261119-max');OLD=Path('runs/strategy-diagnosis-20261119/curriculum32');SOURCE=Path('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt')
def save(path,value):
 t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(value,ensure_ascii=False,indent=2));t.replace(path)
def make_model(variant,device):
 model=SharedSpatialPolicy().to(device)
 path=SOURCE if variant=='source-ppo' else OLD/'existing-head-student.pt'
 model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
 if variant!='source-ppo':
  cell=torch.load(OLD/(variant+'-cell.pt'),map_location='cpu',weights_only=False);model.combat.cell_query.load_state_dict(cell['query']);model.combat.cell_bias.load_state_dict(cell['bias'])
  if variant=='nonlinear-residual':
   residual=nn.Sequential(nn.Linear(384,128),nn.SiLU(),nn.Linear(128,64)).to(device);residual.load_state_dict(cell['residual']);model.combat.cell_query=ResidualQuery(model.combat.cell_query,residual)
 model.eval();return model

def main():
 OUT.mkdir(exist_ok=True);torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
 catalog=json.loads(Path('runs/layout-exploration-20261116/catalog.json').read_text());cases=[r for r in catalog['eligible'] if r['split']=='validation'];assert len(cases)==97 and len({r['entry']['id'] for r in cases})==97
 source=make_model('source-ppo','cuda:0');planned=[]
 for i,item in enumerate(cases):
  seed=71000+i;torch.manual_seed(seed);random.seed(seed);scenario,profile=task_from_record(item,seed);plan,_=sample_plan(source.draft,scenario,profile);validate_army_plan(plan,profile)
  planned.append(dict(index=i,layout_id=item['entry']['id'],th=item['entry']['townhall'],family=item['family'],scenario=scenario,profile=profile,plan=plan,rng=torch.cuda.get_rng_state('cuda:0')))
 manifest=[{k:v for k,v in r.items() if k!='rng'} for r in planned];save(OUT/'full-validation-cases.json',manifest);torch.save([r['rng'] for r in planned],OUT/'validation-rng.pt')
 save(OUT/'max-architecture-protocol.json',dict(attack_policy=ATTACK_POLICY,source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),validation_maps=97,unique_families=len({r['family'] for r in planned}),hypothesis='A targeted nonlinear spatial readout improved teacher-state fitting and greedy TRAIN battles but not sampled TRAIN battles. Test original and matched spatial heads on the complete validation split under fixed maximum offense.',controls='Same D32 source draft, same max account, same source defense, same army, same private RNG per case. Compare linear/nonlinear arms causally; source PPO is a performance reference with a different training history.',scope='Single sampled rollout per map and variant, combat comparison with fixed common learned armies. Not a full end-to-end draft retraining or proof of convergence.',level_policy='Maximum ordinary troop/spell/hero/equipment levels at matching TH. No donated reinforcements; no new engine operations.',selection='No production model promotion from teacher fitting. Use native three-star rates, paired per-map differences and TH strata; expand only a useful direction. Old reduced-level metrics remain a separate regime.'))
 del source;torch.cuda.empty_cache();rows=[];began=time.monotonic()
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pending={};actors=[]
  for variant,device in [('source-ppo','cuda:0'),('linear-continued','cuda:2'),('nonlinear-residual','cuda:3')]:
   model=make_model(variant,device);actor=Actor(model.combat);actors.append((model,actor));pool=stack.enter_context(ProcessRollouts(actor,env,workers=6,packed_observations=True,max_batch=32,wait_seconds=.003))
   for case in planned:
    f=pool.submit(case['scenario'],case['profile'],case['plan'],version=0,layout_id=case['layout_id'],label='max-attack-full-validation',inference_rng_state=case['rng']);pending[f]=(variant,case)
  save(OUT/'max-architecture-progress.json',dict(state='evaluating',completed=0,total=len(pending),attack_policy=ATTACK_POLICY))
  for f in as_completed(pending):
   variant,case=pending[f]
   try:
    e,_=f.result();row=dict(variant=variant,index=case['index'],layout_id=case['layout_id'],th=case['th'],completed=True,**{k:e[k] for k in ('stars','damage','remaining','score','decisions','rejected_commands','action_counts')})
   except Exception as error:row=dict(variant=variant,index=case['index'],layout_id=case['layout_id'],th=case['th'],completed=False,error=str(error))
   rows.append(row);save(OUT/'max-architecture-results.json',rows);save(OUT/'max-architecture-progress.json',dict(state='evaluating',completed=len(rows),total=len(pending),elapsed_seconds=time.monotonic()-began,attack_policy=ATTACK_POLICY));print(json.dumps(row),flush=True)
 summary=[]
 for variant in ('source-ppo','linear-continued','nonlinear-residual'):
  rr=[r for r in rows if r['variant']==variant];ok=[r for r in rr if r['completed']];summary.append(dict(variant=variant,cases=len(rr),errors=len(rr)-len(ok),three_star_rate=sum(r['stars']==3 for r in ok)/len(rr),mean_stars=sum(r['stars'] for r in ok)/len(ok) if ok else None,mean_damage=sum(r['damage'] for r in ok)/len(ok) if ok else None,by_th=[dict(th=th,cases=sum(r['th']==th for r in rr),three_star=sum(r['th']==th and r['stars']==3 for r in ok),mean_stars=sum(r['stars'] for r in ok if r['th']==th)/sum(r['th']==th for r in ok)) for th in sorted({r['th'] for r in ok})]))
 lookup={(r['variant'],r['index']):r for r in rows};pairs=[]
 for left,right in [('linear-continued','nonlinear-residual'),('source-ppo','nonlinear-residual')]:
  diffs=[];star_diffs=[]
  for i in range(97):
   a=lookup[(left,i)];b=lookup[(right,i)]
   if a['completed'] and b['completed']:diffs.append(int(b['stars']==3)-int(a['stars']==3));star_diffs.append(b['stars']-a['stars'])
  pairs.append(dict(control=left,treatment=right,cases=len(diffs),three_star_gains=diffs.count(1),three_star_losses=diffs.count(-1),mean_star_delta=sum(star_diffs)/len(star_diffs)))
 result=dict(state='complete',attack_policy=ATTACK_POLICY,results=summary,paired=pairs,elapsed_seconds=time.monotonic()-began);save(OUT/'max-architecture-summary.json',result);save(OUT/'max-architecture-progress.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
