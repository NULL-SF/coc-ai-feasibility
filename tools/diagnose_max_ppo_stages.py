"""Frozen-checkpoint draft/combat crossover under common per-case battle RNG.

Validation diagnostics only: no trajectory is used for training. Each phase
uses its own complete checkpoint encoder, so crossover does not splice weights
from two encoders into an invalid policy.
"""
import argparse,json,random,time
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import as_completed
import torch
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from training.spatial_draft import sample_plan
from training.process_rollout import ProcessRollouts
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle,validate_army_plan
ROOT=Path('runs/attack-model-research-20261119-max')
SOURCE=Path('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt')
def save(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2));t.replace(p)
def main():
 a=argparse.ArgumentParser();a.add_argument('--candidate',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--device',default='cuda:0');a.add_argument('--workers',type=int,default=3);a.add_argument('--repeats',type=int,default=1);a.add_argument('--rng-offset',type=int,default=0);args=a.parse_args()
 out=args.output;out.mkdir(exist_ok=True)
 if (out/'protocol.json').exists():raise RuntimeError('Use a fresh diagnostic output')
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;models={};versions={}
 for name,path in [('source',SOURCE),('candidate',args.candidate)]:
  state=torch.load(path,map_location='cpu',weights_only=False);cfg=state.get('config',{});m=SharedSpatialPolicy(recurrent=cfg.get('recurrent',True),public_combat_stats=cfg.get('public_combat_stats',False),resource_map_attention=cfg.get('resource_map_attention',False),decision_capacity=cfg.get('decision_capacity',0)).to(args.device);m.load_state_dict(state['model']);m.eval();models[name]=m;versions[name]=state.get('version');torch.save(dict(model=state['model'],config=cfg,version=state.get('version')),out/(name+'.pt'))
 catalog=json.loads((ROOT/'catalog-max.json').read_text());cases=[r for r in catalog['eligible'] if r['split']=='validation'];planned=[]
 for repeat in range(args.rng_offset,args.rng_offset+args.repeats):
  for i,item in enumerate(cases):
   seed=71000+repeat*1000+i;s,p=task_from_record(item,seed);plans={}
   for name,m in models.items():
    torch.manual_seed(seed);random.seed(seed);plans[name],_=sample_plan(m.draft,s,p);validate_army_plan(plans[name],p)
    if name=='source':rng=torch.cuda.get_rng_state(args.device)
   planned.append((item,s,p,plans,rng,repeat))
 save(out/'protocol.json',dict(hypothesis='Separate army selection from actual battle-control improvement in a promising PPO checkpoint.',versions=versions,cases=len(cases),repeats=args.repeats,rng_offset=args.rng_offset,candidate=str(args.candidate),controls='Four complete phase checkpoint combinations. Same max profile, original defense, same source post-draft battle RNG across all four combinations on each case. Candidate draft uses its own checkpoint encoder; candidate combat uses its own checkpoint encoder.',scope='Frozen full97 VALIDATION diagnostic; no teacher actions and no learning. Common RNG differs from official candidate evaluation which starts combat after its own draft RNG consumption. No test data used.'))
 rows=[];began=time.monotonic()
 with ExitStack() as stack:
  svc=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True));pools={n:stack.enter_context(ProcessRollouts(m.combat,env,workers=args.workers,packed_observations=True,max_batch=32,wait_seconds=.003)) for n,m in models.items()};jobs={}
  for item,s,p,plans,rng,repeat in planned:
   for draft in models:
    for combat,pool in pools.items():
     f=pool.submit(s,p,plans[draft],version=0,layout_id=item['entry']['id'],label='max-ppo-crossover',inference_rng_state=rng);jobs[f]=(item,draft,combat,repeat)
  for f in as_completed(jobs):
   item,draft,combat,repeat=jobs[f];e,_=f.result();rows.append(dict(repeat=repeat,layout_id=item['entry']['id'],th=item['entry']['townhall'],draft=draft,combat=combat,**{k:e[k] for k in ['stars','damage','score','remaining','decisions','rejected_commands']}));save(out/'results.json',rows);save(out/'progress.json',dict(state='running',completed=len(rows),total=len(jobs),elapsed_seconds=time.monotonic()-began))
 groups=[]
 for d in models:
  for c in models:
   rr=[x for x in rows if x['draft']==d and x['combat']==c];groups.append(dict(draft=d,combat=c,cases=len(rr),three_star_rate=sum(x['stars']==3 for x in rr)/len(rr),mean_stars=sum(x['stars'] for x in rr)/len(rr),mean_damage=sum(x['damage'] for x in rr)/len(rr),high_th_three_star=sum(x['stars']==3 and x['th']>=15 for x in rr),high_th_cases=sum(x['th']>=15 for x in rr)))
 summary=dict(state='complete',results=groups,versions=versions,elapsed_seconds=time.monotonic()-began);save(out/'summary.json',summary);save(out/'progress.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
