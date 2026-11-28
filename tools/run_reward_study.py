"""Launch the fixed four-arm reward study and maintain source-backed curves."""
import json,os,subprocess,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def plot(jobs,output,eval_cases=18):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
 for job in jobs:
  f=ROOT/job['directory']/'metrics.jsonl'
  if not f.exists():continue
  rows=[]
  for line in f.read_text().splitlines():
   try:rows.append(json.loads(line))
   except json.JSONDecodeError:pass
  val=[r for r in rows if r['event']=='validation' and r['cases']==eval_cases];up=[r for r in rows if r['event']=='update']
  for ax,key in [(axes[0,0],'mean_stars'),(axes[0,1],'mean_damage')]:
   ax.plot([r['version'] for r in val],[r[key] for r in val],'o-',label=job['arm'])
  axes[1,0].plot([r['elapsed']/60 for r in val],[r['mean_stars'] for r in val],'o-',label=job['arm'])
  axes[1,1].plot([r['version'] for r in up],[64/(r['collection_seconds']+r['optimizer_seconds']) for r in up],label=job['arm'])
 for ax,title,x,y in [(axes[0,0],'Fixed validation stars','Update','Stars'),(axes[0,1],'Fixed validation destruction','Update','Destruction (%)'),(axes[1,0],'Stars versus elapsed time','Minutes','Stars'),(axes[1,1],'Collection + PPO throughput','Update','Battles / second')]:
  ax.set(title=title,xlabel=x,ylabel=y);ax.grid(alpha=.2)
  if ax.lines:ax.legend()
 fig.savefig(output/'curves.png',dpi=160);fig.savefig(output/'curves.svg');plt.close(fig)

def main():
 os.chdir(ROOT);output=ROOT/'runs/reward-study-20261119';output.mkdir(exist_ok=True)
 checkpoint='runs/layout-exploration-20261116/long-gru/best.pt';jobs=[]
 for arm,reward,adv,device in [('A','terminal','mc','cuda:0'),('B','event','mc','cuda:2'),('C','event','gae','cuda:3'),('D','terminal','gae','cuda:4')]:
  directory=Path(f'runs/layout-exploration-20261116/reward-{arm}-20261119');directory.mkdir(exist_ok=True)
  config=dict(seed=17,recurrent=True,advantage=adv,draft_advantage='mc',gae_lambda=.999,critic_target='mc',reward_mode=reward,
   repeats=1,lr=.0003,batch_battles=64,minibatch_episodes=16,ppo_epochs=3,warmup_updates=0,eval_cases=18,evaluate_every=4,
   minimum_updates=128,maximum_updates=32,patience=12,minimum_gain=.03,initial_checkpoint=checkpoint,critic_calibration_updates=2,skip_test=True,
   runtime_overrides=dict(rollout_workers=6,battle_backend='host-bionic',backend='host-bionic',sampler='process'))
  path=directory/'config.json';path.write_text(json.dumps(config,indent=2)+'\n')
  if (directory/'metrics.jsonl').exists():raise RuntimeError(f'Refusing to overwrite existing run: {directory}')
  env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
  cmd=[str(ROOT/'.venv/bin/python'),'-u','-m','training.layout_exploration','--config',str(path),'--catalog','runs/layout-exploration-20261116/catalog.json','--output',str(directory),'--device',device]
  with (directory/'run.log').open('ab') as stream:proc=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
  jobs.append(dict(arm=arm,pid=proc.pid,device=device,directory=str(directory),command=cmd));(output/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n');print(arm,proc.pid,flush=True)
 while True:
  statuses=[]
  for job in jobs:
   directory=ROOT/job['directory'];f=directory/'summary.json';failure=directory/'failure.json'
   state=json.loads(f.read_text()) if f.exists() else json.loads(failure.read_text()) if failure.exists() else json.loads((directory/'status.json').read_text()) if (directory/'status.json').exists() else {'state':'starting'}
   state=dict(arm=job['arm'],pid=job['pid'],directory=job['directory'],result=state);statuses.append(state)
  (output/'progress.json').write_text(json.dumps(dict(timestamp=time.time(),runs=statuses),indent=2)+'\n')
  plot(jobs,output)
  if all((ROOT/j['directory']/'summary.json').exists() or (ROOT/j['directory']/'failure.json').exists() for j in jobs):break
  time.sleep(30)
if __name__=='__main__':main()
