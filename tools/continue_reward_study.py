"""Continue MC/GAE finalists with full-validation checkpoint selection."""
import os,json,subprocess,time
from pathlib import Path
from tools.run_reward_study import plot
ROOT=Path(__file__).resolve().parents[1]
def main():
 os.chdir(ROOT);out=ROOT/'runs/reward-study-20261119/full-validation';out.mkdir(exist_ok=True);jobs=json.loads((out.parent/'continuation-jobs.json').read_text())
 for j in jobs:
  d=ROOT/j['directory'];env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
  cmd=[str(ROOT/'.venv/bin/python'),'-u','-m','training.layout_exploration','--config',str(d/'config.json'),'--catalog','runs/layout-exploration-20261116/catalog.json','--output',str(d),'--device',j['device'],'--resume']
  with (d/'run.log').open('ab') as f:p=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  j['pid']=p.pid;print(j['arm'],p.pid,flush=True)
 (out/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
 while True:
  progress=[]
  for j in jobs:
   d=ROOT/j['directory'];f=d/'summary.json';e=d/'failure.json';s=d/'status.json';result=json.loads(f.read_text()) if f.exists() else json.loads(e.read_text()) if e.exists() else json.loads(s.read_text()) if s.exists() else {'state':'starting'};progress.append(dict(arm=j['arm'],pid=j['pid'],result=result))
  (out/'progress.json').write_text(json.dumps(dict(timestamp=time.time(),runs=progress),indent=2)+'\n');plot(jobs,out,eval_cases=97)
  if all((ROOT/j['directory']/'summary.json').exists() or (ROOT/j['directory']/'failure.json').exists() for j in jobs):break
  time.sleep(30)
 results=[]
 for j in jobs:
  f=ROOT/j['directory']/'summary.json'
  if not f.exists():raise RuntimeError(f'Continuation failed: {j["directory"]}')
  s=json.loads(f.read_text());rows=json.loads((ROOT/j['directory']/f'validation-{s["updates"]:04d}.json').read_text())['results'];t=sum(r['remaining'] for r in rows if r['stars']==3)/max(1,sum(r['stars']==3 for r in rows));results.append(dict(arm=j['arm'],directory=j['directory'],summary=s,rank=[s['full_validation']['mean_stars'],s['full_validation']['mean_damage'],t]))
 winner=max(results,key=lambda r:r['rank']);(out/'comparison.json').write_text(json.dumps(dict(runs=results,winner=winner['arm'],checkpoint=winner['summary']['best_checkpoint'],status='validation_plateau',timestamp=time.time()),indent=2)+'\n')
 print('COMPLETE',winner['arm'],winner['summary']['full_validation'],flush=True)
if __name__=='__main__':main()
