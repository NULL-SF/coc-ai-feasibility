"""Run equal full-validation checks of final policies and write paired comparisons."""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 os.chdir(ROOT);out=ROOT/'runs/reward-study-20261119';jobs=json.loads((out/'jobs.json').read_text());active={};launched=[]
 while True:
  for j in jobs:
   arm=j['arm'];d=ROOT/j['directory']
   if arm not in active and (d/'summary.json').exists():
    log=d/'latest-full-validation.log';env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with log.open('ab') as f:p=subprocess.Popen([str(ROOT/'.venv/bin/python'),'-u','tools/evaluate_reward_study_latest.py','--directory',j['directory'],'--device',j['device']],env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    active[arm]=p;launched.append(dict(arm=arm,pid=p.pid,log=str(log)));(out/'full-validation-jobs.json').write_text(json.dumps(launched,indent=2)+'\n');print('START',arm,p.pid,flush=True)
  states=[]
  for j in jobs:
   d=ROOT/j['directory'];p=active.get(j['arm']);result=d/'latest-full-validation.json'
   states.append(dict(arm=j['arm'],state='complete' if result.exists() else 'failed' if p and p.poll() is not None else 'evaluating' if p else 'waiting_for_training',pid=p.pid if p else None))
  (out/'full-validation-progress.json').write_text(json.dumps(states,indent=2)+'\n')
  if len(active)==len(jobs) and all(p.poll() is not None for p in active.values()):break
  time.sleep(10)
 if any(p.returncode for p in active.values()):raise RuntimeError('Full validation failed; inspect per-run logs')
 final={j['arm']:json.loads((ROOT/j['directory']/'latest-full-validation.json').read_text()) for j in jobs};baseline={r['layout_id']:r for r in final['A']['results']};rows=[]
 for j in jobs:
  f=final[j['arm']];s=json.loads((ROOT/j['directory']/'summary.json').read_text());by={}
  for r in f['results']:
   th=r['layout_details']['townhall'];group='TH1-6' if th<=6 else 'TH7-11' if th<=11 else 'TH12-15' if th<=15 else 'TH16-18';by.setdefault(group,[]).append(r)
  row=dict(arm=j['arm'],directory=j['directory'],updates=s['updates'],joint_updates=s['updates']-2,training_battles=64*s['updates'],selected_version=s['selected_version'],selected_full_validation=s['full_validation'],final_full_validation={k:v for k,v in f.items() if k not in ['results']},by_townhall={g:dict(cases=len(rs),mean_stars=sum(r['stars'] for r in rs)/len(rs),mean_damage=sum(r['damage'] for r in rs)/len(rs),three_star_rate=sum(r['stars']==3 for r in rs)/len(rs)) for g,rs in by.items()})
  row['paired_vs_final_A']=dict(stars_wins=sum(r['stars']>baseline[r['layout_id']]['stars'] for r in f['results']),stars_ties=sum(r['stars']==baseline[r['layout_id']]['stars'] for r in f['results']),stars_losses=sum(r['stars']<baseline[r['layout_id']]['stars'] for r in f['results']))
  rows.append(row)
 report=dict(scope='32-round continuation screening from identical best checkpoint, including 2 value-head calibration rounds and 30 joint PPO updates. Not a convergence claim; no new independent test set used.',baseline_checkpoint='runs/layout-exploration-20261116/long-gru/best.pt',baseline_full_validation=json.loads(Path('runs/layout-exploration-20261116/long-gru/summary.json').read_text())['full_validation'],runs=rows,completed_at=time.time())
 (out/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
