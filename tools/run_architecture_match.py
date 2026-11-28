"""Controlled shared-backbone architecture comparison on original layouts."""
import json,os,subprocess,time
from pathlib import Path
from tools.run_reward_study import plot
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/architecture-match-20261119'

def main():
 os.chdir(ROOT);OUT.mkdir(exist_ok=True)
 jobs=[];processes=[]
 variants=[('baseline','baseline',False,'cuda:0'),('resource-map','baseline',True,'cuda:2'),('global-map','grid-attention',False,'cuda:3'),('combined','grid-attention',True,'cuda:4')]
 # Prepare all concrete configs before launching any processes.
 for name,architecture,resource,device in variants:
  directory=Path('runs/layout-exploration-20261116')/('matched-'+name+'-20261119');directory.mkdir(exist_ok=True)
  if (directory/'metrics.jsonl').exists():raise RuntimeError(f'Existing run: {directory}')
  config=dict(seed=17,recurrent=True,advantage='gae',draft_advantage='mc',gae_lambda=.999,critic_target='mc',reward_mode='terminal',repeats=1,lr=.0003,batch_battles=64,minibatch_episodes=16,ppo_epochs=3,warmup_updates=0,eval_cases=97,evaluate_every=4,minimum_updates=64,patience=12,minimum_gain=.03,initial_checkpoint='runs/layout-exploration-20261116/long-gru/best.pt',initialization='baseline-residual',critic_calibration_updates=2,skip_test=True,selection='native_lexicographic',architecture=architecture,resource_map_attention=resource,runtime_overrides=dict(rollout_workers=6,battle_backend='host-bionic',backend='host-bionic',sampler='process'))
  (directory/'config.json').write_text(json.dumps(config,indent=2)+'\n')
  jobs.append(dict(arm=name,directory=str(directory),device=device))
 (OUT/'protocol.json').write_text(json.dumps(dict(objective='Find useful architecture changes on original layout dataset; capability probes are diagnostic, not selection criteria',controls=['Identical initial actual policy and old weights retained; new additive outputs initialized to zero','Same original CPU simulator including command rate limiting; same action contract','Same train/validation split, seed, 64-battle batch, PPO and terminal reward','Shared backbone and independent draft/combat heads in every candidate','Full 97-case validation every 4 updates; no repeated test selection'],comparisons=variants,stop='At least 64 updates and complete training-layout coverage, then 12 full validations without material progress; no fixed maximum',interpretation='Incremental architecture adaptation from a common trained policy, not exhaustive optimality or from-scratch ranking',previous_correction='Same-tick deployment is supported subject to original rate limiting; forced consecutive-tick patch reverted'),indent=2))
 for job in jobs:
  d=Path(job['directory']);cmd=[str(ROOT/'.venv/bin/python'),'-u','-m','training.layout_exploration','--config',str(d/'config.json'),'--catalog','runs/layout-exploration-20261116/catalog.json','--output',str(d),'--device',job['device']]
  with (d/'run.log').open('ab') as f:p=subprocess.Popen(cmd,env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  processes.append(p);job['pid']=p.pid;print(job['arm'],p.pid,flush=True)
 (OUT/'jobs.json').write_text(json.dumps(jobs,indent=2))
 while True:
  progress=[]
  for job,p in zip(jobs,processes):
   d=Path(job['directory']);state={'state':'starting'}
   for file in ('summary.json','failure.json','status.json'):
    if (d/file).exists():
     try:state=json.loads((d/file).read_text())
     except json.JSONDecodeError:continue
     break
   if p.poll() is not None and not (d/'summary.json').exists():state=dict(state='failed',exit_code=p.returncode,previous=state)
   progress.append(dict(arm=job['arm'],pid=p.pid,result=state))
  (OUT/'progress.json').write_text(json.dumps(dict(timestamp=time.time(),runs=progress),indent=2))
  plot(jobs,OUT,eval_cases=97)
  if all(p.poll() is not None for p in processes):break
  time.sleep(30)
if __name__=='__main__':main()
