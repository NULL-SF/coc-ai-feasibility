"""Pilot fixed classic-army reachability without changing the battle engine."""
import gzip,pickle,json,time
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import as_completed
import torch
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from tools.diagnose_strategy_stages import ControlActor
from tools.build_max_attack_corpus import JournalActor
from training.layout_rollout import episode
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
ROOT=Path('runs/attack-model-research-20261119-max');OUT=ROOT/'fixed-army-anchors'
def save(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));t.replace(p)
def main():
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
 with gzip.open(OUT/'th11-cases.pkl.gz','rb') as f:cases=pickle.load(f)
 fixed=json.loads((OUT/'th11-fixed-plan.json').read_text());model=SharedSpatialPolicy().to('cuda:2');model.load_state_dict(torch.load('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt',map_location='cpu',weights_only=False)['model']);model.eval();rows=[];began=time.monotonic()
 with ExitStack() as stack:
  svc=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True));pools={mode:stack.enter_context(ProcessRollouts(ControlActor(model.combat,mode),env,workers=2,packed_observations=False,max_batch=16,wait_seconds=.003)) for mode in ['policy','template']};jobs={}
  for i,r in enumerate(cases):
   c=r['case']
   for mode,pool in pools.items():
    for trial in range(4):
     rng=torch.Generator(device='cuda:2').manual_seed(442000+i*100+trial).get_state();f=pool.submit(c['scenario'],fixed['profile'],fixed['plan'],version=0,layout_id=c['entry']['id'],label='fixed-classic-army-feasibility',inference_rng_state=rng);jobs[f]=(i,c,mode,trial)
  for f in as_completed(jobs):
   i,c,mode,trial=jobs[f];e,steps=f.result();rows.append(dict(layout_id=c['entry']['id'],mode=mode,trial=trial,**{k:e[k] for k in ['stars','damage','decisions','rejected_commands']}))
   if e['stars']==3:
    with gzip.open(OUT/f'th11-winner-{i}-{mode}-{trial}.pkl.gz','wb') as stream:pickle.dump(dict(case=dict(c,profile=fixed['profile']),episode=e,steps=steps),stream)
   save(OUT/'pilot-results.json',rows);save(OUT/'pilot-progress.json',dict(state='running',completed=len(rows),total=len(jobs),elapsed_seconds=time.monotonic()-began))
 summary=dict(state='complete',cases=len(cases),native_battles=len(rows),known_reachable_classic_army_layouts=sorted({r['layout_id'] for r in rows if r['stars']==3}),results=rows,scope='Fixed-army feasibility from existing learned control and a simple public-state template. Failure of these limited candidates is not proof that the classic army cannot three-star.',elapsed_seconds=time.monotonic()-began);save(OUT/'pilot-summary.json',summary);save(OUT/'pilot-progress.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
