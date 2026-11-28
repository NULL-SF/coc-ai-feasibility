"""Render measured capability curves and component controls, without training."""
import json,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('runs/strategy-diagnosis-20261119');FIT=ROOT/'real-layout-fit'
def read(path,default=None):
 try:return json.loads(path.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return default

def render():
 fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
 summary=read(ROOT/'paired-summary.json',[])
 if summary:
  labels=[r['plan']+' / '+r['combat'] for r in summary];axes[0,0].barh(labels,[r['mean_stars'] for r in summary]);axes[0,0].set_xlim(0,3)
 axes[0,0].set(title='Fixed account/map component controls (12 maps x 3)',xlabel='Mean native stars; plan / combat')
 for name,offset,label in [('frozen-backbone',0,'Frozen backbone'),('full-backbone',0,'Full backbone'),('continued-full',120,'Full backbone, continued'),('resource-control',360,'Original decoder, control'),('resource-interaction',360,'State-resource interaction')]:
  rr=read(FIT/(name+'-curve.json'),[])
  if rr:axes[0,1].plot([r['epoch']+offset for r in rr],[r.get('teacher_action_nll',r.get('nll')) for r in rr],label=label)
 axes[0,1].set(title='Teacher action fitting (4 original TRAIN maps)',xlabel='Teacher passes',ylabel='Action negative log likelihood')
 if axes[0,1].lines:axes[0,1].legend(fontsize=8)
 native=read(FIT/'summary.json',[]);continuation=read(FIT/'continued-evaluation.json',[]);intervention=read(FIT/'resource-intervention-summary.json',[])
 for split,color in [('train','tab:blue'),('heldout','tab:orange')]:
  points=[]
  for name,epoch in [('initial',0),('full-backbone',120)]:
   rr=[r for r in native if r['model']==name and r['split']==split]
   if rr:points.append((epoch,rr[0]['three_star_rate']*100))
  rr=[r for r in continuation if r['split']==split and r['mode']=='sampled']
  if len(rr)==16:points.append((360,100*sum(r['stars']==3 for r in rr)/len(rr)))
  rr=[r for r in intervention if r['split']==split and r['mode']=='sampled' and r['variant']=='control']
  if rr:points.append((480,100*rr[0]['three_star_rate']))
  if points:axes[1,0].plot([x for x,y in points],[y for x,y in points],'o-',label=split,color=color)
 axes[1,0].set(title='Fresh single-rollout native evaluation (16 per point)',xlabel='Teacher passes, original architecture',ylabel='Three-star rate (%)',ylim=(0,100))
 if axes[1,0].lines:axes[1,0].legend()
 if intervention:
  rr=[r for r in intervention if r['mode']=='sampled'];axes[1,1].bar([r['variant']+' / '+r['split'] for r in rr],[r['three_star_rate']*100 for r in rr]);axes[1,1].tick_params(axis='x',labelrotation=20)
 else:axes[1,1].text(.5,.5,'Targeted resource-head intervention\nNative evaluation pending',ha='center',va='center',transform=axes[1,1].transAxes)
 axes[1,1].set(title='Same-start decoder intervention',ylabel='Native three-star rate (%)',ylim=(0,100))
 for ax in axes.flat:ax.grid(axis='x' if ax is axes[0,0] else 'y',alpha=.2)
 fig.savefig(ROOT/'research-curves.png',dpi=160);plt.close(fig)
 status=dict(updated=time.time(),component_control='complete',real_layout_fit='complete' if native else 'running',continued_fit='complete' if (FIT/'continued-complete.json').exists() else 'running',targeted_decoder='complete' if intervention else 'running',trajectory_coverage='complete' if (FIT/'aggregation-summary.json').exists() else 'running')
 (ROOT/'research-progress.json').write_text(json.dumps(status,indent=2))
while True:
 render()
 if (FIT/'aggregation-summary.json').exists():break
 time.sleep(20)
