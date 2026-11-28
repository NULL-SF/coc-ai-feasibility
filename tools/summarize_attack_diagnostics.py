"""Report only complete paired diagnostic cohorts; retain intervention misses."""
import json,time
from pathlib import Path
ROOT=Path('runs/attack-model-research-20261119-max')
def read(p,default):
 try:return json.loads(p.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return default
def render():
 rows=[]
 for folder in ['ppo-stage-crossover-v28','ppo-stage-crossover-v28-repeated']:
  for r in read(ROOT/folder/'results.json',[]):rows.append(dict(r,repeat=r.get('repeat',0)))
 arms=[(a,b) for a in ['source','candidate'] for b in ['source','candidate']];repeats=sorted({r['repeat'] for r in rows});complete=[rep for rep in repeats if all(len({r['layout_id'] for r in rows if r['repeat']==rep and (r['draft'],r['combat'])==arm})==97 for arm in arms)];matrix=[]
 for d,c in arms:
  rr=[r for r in rows if r['repeat'] in complete and r['draft']==d and r['combat']==c]
  if rr:matrix.append(dict(draft=d,combat=c,cases=len(rr),three_star=sum(r['stars']==3 for r in rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr),mean_stars=sum(r['stars'] for r in rr)/len(rr),high_th_three_star=sum(r['stars']==3 and r['th']>=15 for r in rr),high_th_cases=sum(r['th']>=15 for r in rr)))
 timing=read(ROOT/'timing-intervention/results.json',[]);common=[]
 for ident in sorted({r['layout_id'] for r in timing}):
  rr=[r for r in timing if r['layout_id']==ident]
  if {r['scale'] for r in rr}=={1,4,16}:common+=rr
 controls=[r for r in common if r['scale']==1];valid=all(r['stars']==r['source_stars'] and r['damage']==r['source_damage'] and not r['substitution_misses'] and not r['rejected_commands'] for r in controls);groups=[]
 for scale in [1,4,16]:
  rr=[r for r in common if r['scale']==scale]
  if rr:groups.append(dict(scale=scale,cases=len(rr),three_star=sum(r['stars']==3 for r in rr),mean_stars=sum(r['stars'] for r in rr)/len(rr),mean_damage=sum(r['damage'] for r in rr)/len(rr),maps_with_misses=sum(bool(r['substitution_misses']) for r in rr)))
 result=dict(updated=time.time(),crossover=dict(complete_paired_repeats=complete,results=matrix,scope='Fixed source/v28 checkpoint repeated attacks; not training seeds. Each reported repeat has all4arms and97unique maps.'),timing=dict(complete_paired_cases=len(controls),baseline_reproduction_passed=valid if controls else None,results=groups,scope='Same TRAIN army and command program, stretched timestamps. Scaled-schedule unavailable controls retained and counted; not student model performance.'))
 p=ROOT/'diagnostic-summary.tmp.json';p.write_text(json.dumps(result,indent=2));p.replace(ROOT/'diagnostic-summary.json');return result
if __name__=='__main__':print(json.dumps(render(),indent=2))
