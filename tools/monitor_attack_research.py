"""Refresh source-backed research figures without changing experiments."""
import json,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('runs/attack-model-research-20261119-max')
def read(name,default=None):
 try:return json.loads((ROOT/name).read_text())
 except (FileNotFoundError,json.JSONDecodeError):return default

def render():
 fig,axes=plt.subplots(2,3,figsize=(17,10),constrained_layout=True);full=read('max-architecture-summary.json');components=read('max-components-summary.json');opening=read('max-opening-summary.json');student=read('max-readout-summary.json')
 if full:
  rr=full['results'];axes[0,0].bar(['Original PPO','Linear control','Nonlinear cell'],[r['three_star_rate']*100 for r in rr]);axes[0,0].set(title='Complete97 max-offense validation',ylabel='Native three-star %',ylim=(0,100))
  rr=rr[0]['by_th'];axes[0,1].bar([r['th'] for r in rr],[100*r['three_star']/r['cases'] for r in rr]);axes[0,1].set(title='Original PPO: max-level validation by TH',xlabel='Town hall',ylabel='Native three-star %',ylim=(0,100));axes[0,1].set_xticks(range(1,19,2))
 if components:
  rr=components['arms'];axes[0,2].bar([r['army']+' / '+r['combat'] for r in rr],[r['three_star_rate']*100 for r in rr]);axes[0,2].set(title='Max-level components (12 maps x3)',ylabel='Native three-star %',ylim=(0,100));axes[0,2].tick_params(axis='x',rotation=20)
 curve=read('max-readout-curve.json',[])
 for key in ('resource_nll','count_nll','cell_nll'):
  if curve:axes[1,0].plot([r['epoch'] for r in curve],[r[key] for r in curve],label=key)
 axes[1,0].set(title='Original frozen PPO representation, fresh20 TRAIN maps',xlabel='Cached teacher passes',ylabel='Per-map action NLL (not battle success)')
 if curve:axes[1,0].legend(fontsize=8)
 if opening:
  rr=opening['results'];axes[1,1].bar([r['mode'] for r in rr],[100*r['three_star_rate'] for r in rr]);axes[1,1].tick_params(axis='x',rotation=20)
 else:
  n=len(read('max-opening-results.json',[]));axes[1,1].text(.5,.5,f'Opening interventions: {n}/80 battles\nComplete outcomes before aggregation',ha='center',va='center',transform=axes[1,1].transAxes)
 axes[1,1].set(title='Known reachable max-level TRAIN opening diagnosis',ylabel='Three-star % (oracle arms are diagnostic)',ylim=(0,100))
 if student and full:
  a=full['results'][0];b=next(r for r in student['results'] if r['split']=='validation');axes[1,2].bar(['Original PPO','Fresh TRAIN-readout fit'],[a['three_star_rate']*100,b['three_star_rate']*100]);axes[1,2].set(title='Fresh supervised readout: complete97 validation',ylabel='Native single-rollout three-star %',ylim=(0,100))
 else:
  p=read('max-readout-progress.json',{});axes[1,2].text(.5,.5,'Fresh TRAIN-readout native evaluation\n'+str(p.get('state','pending'))+' '+str(p.get('completed','')),ha='center',va='center',transform=axes[1,2].transAxes)
 for ax in axes.flat:ax.grid(axis='y',alpha=.2)
 fig.savefig(ROOT/'research-curves.tmp.png',dpi=150);plt.close(fig);(ROOT/'research-curves.tmp.png').replace(ROOT/'research-curves.png')
 controller_summary=read('resource-controllers/summary.json');fig,aa=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
 for variant in ('existing','ff-dynamic','ff-context','gru-context'):
  curve=read('resource-controllers/'+variant+'-curve.json',[])
  if curve:
   aa[0,0].plot([r['epoch'] for r in curve],[r['nll'] for r in curve],label=variant)
   aa[0,1].plot([r['epoch'] for r in curve],[100*r['resource_accuracy'] for r in curve],label=variant)
 aa[0,0].set(title='Matched resource/count fitting: 20 max-level TRAIN maps',xlabel='Teacher passes',ylabel='Resource + count NLL');aa[0,0].legend(fontsize=8)
 aa[0,1].set(title='Teacher-state resource choice accuracy',xlabel='Teacher passes',ylabel='Accuracy %',ylim=(0,100));aa[0,1].legend(fontsize=8)
 if controller_summary:
  rr=controller_summary['results']
  for mode in ('greedy','sampled'):
   rows=[r for r in rr if r['split']=='train' and r['mode']==mode];aa[1,0].plot([r['variant'] for r in rows],[100*r['three_star_rate'] for r in rows],'o-',label=mode)
  aa[1,0].legend();rows=[r for r in rr if r['split']=='validation'];aa[1,1].bar([r['variant'] for r in rows],[100*r['three_star_rate'] for r in rows]);aa[1,1].axhline(100*42/97,color='black',linestyle='--',label='Original PPO reference');aa[1,1].legend(fontsize=8)
 else:
  pp=read('resource-controllers/progress.json',{});aa[1,0].text(.5,.5,'Native evaluation: '+str(pp.get('completed',0))+'/548',ha='center',va='center',transform=aa[1,0].transAxes);aa[1,1].text(.5,.5,'Full97 validation pending\nNo conclusions from partial case order',ha='center',va='center',transform=aa[1,1].transAxes)
 aa[1,0].set(title='Known-reachable TRAIN: autonomous combat',ylabel='Native three-star %',ylim=(0,100));aa[1,1].set(title='Full97 max-offense validation',ylabel='Native single-rollout three-star %',ylim=(0,100))
 for ax in aa.flat:ax.grid(axis='y',alpha=.2)
 fig.savefig(ROOT/'resource-controller-curves.tmp.png',dpi=150);plt.close(fig);(ROOT/'resource-controller-curves.tmp.png').replace(ROOT/'resource-controller-curves.png')
 status=dict(updated=time.time(),max_architecture=bool(full),max_components=bool(components),max_opening=bool(opening),max_readout=bool(student),resource_controllers=bool(controller_summary));(ROOT/'monitor-status.json').write_text(json.dumps(status,indent=2));return opening is not None and student is not None and controller_summary is not None
if __name__=='__main__':
 while True:
  if render():break
  time.sleep(30)
