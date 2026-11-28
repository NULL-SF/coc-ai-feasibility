"""Monitor verified teacher coverage and the following broader-data controls."""
import json,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('runs/attack-model-research-20261119-max');STUDY=ROOT/'broader-resource-controllers'
def read(path,default=None):
 try:return json.loads(path.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return default

def render():
 fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True);corpus=read(ROOT/'corpus427/progress.json',{});rows=read(ROOT/'corpus427/results.json',[])
 if rows:
  axes[0,0].bar(range(1,19),[sum(r['th']==th and r['stars']==3 for r in rows) for th in range(1,19)]);axes[0,0].set_xticks(range(1,19,2))
 axes[0,0].set(title=f"Fresh verified TRAIN winners so far ({corpus.get('completed',0)}/427 layouts checked)",xlabel='TH; unfinished layouts are not failure labels',ylabel='Confirmed three-star programs (not policy wins)')
 for arm in ('existing','ff-dynamic','ff-context','gru-context'):
  rr=read(STUDY/(arm+'-curve.json'),[])
  if rr:axes[0,1].plot([r['epoch'] for r in rr],[r['nll'] for r in rr],label=arm)
 axes[0,1].set(title='Broader verified TRAIN data: resource/count fitting',xlabel='Teacher passes',ylabel='Per-map NLL')
 if axes[0,1].lines:axes[0,1].legend(fontsize=8)
 summary=read(STUDY/'summary.json');results=summary['results'] if summary else [];protocol=read(STUDY/'protocol.json',{});target=protocol.get('training_evaluation_maps',32)
 raw=read(STUDY/'results.json',[])
 if not results:
  for arm in ('existing','ff-dynamic','ff-context','gru-context'):
   for split,mode in [('train','greedy'),('train','sampled'),('validation','sampled')]:
    rr=[r for r in raw if r['variant']==arm and r['split']==split and r['mode']==mode]
    if len(rr)==(target if split=='train' else 97):results.append(dict(variant=arm,split=split,mode=mode,three_star_rate=sum(r['stars']==3 for r in rr)/len(rr)))
 for mode in ('greedy','sampled'):
  rr=[r for r in results if r['split']=='train' and r['mode']==mode]
  if rr:axes[1,0].plot([r['variant'] for r in rr],[100*r['three_star_rate'] for r in rr],'o-',label=mode)
 if axes[1,0].lines:axes[1,0].legend()
 rr=[r for r in results if r['split']=='validation']
 if rr:axes[1,1].bar([r['variant'] for r in rr],[100*r['three_star_rate'] for r in rr])
 axes[1,1].axhline(100*42/97,color='black',ls='--',label='Original PPO reference');axes[1,1].legend(fontsize=8)
 axes[1,0].set(title=f'Balanced {target}-map TRAIN audit (completed cohorts only)',ylabel='Native three-star %',ylim=(0,100));axes[1,1].set(title='Full97 validation (completed cohorts only)',ylabel='Native single-rollout three-star %',ylim=(0,100))
 for ax in axes.flat:ax.grid(axis='y',alpha=.2)
 fig.savefig(ROOT/'broader-research-curves.tmp.png',dpi=150);plt.close(fig);(ROOT/'broader-research-curves.tmp.png').replace(ROOT/'broader-research-curves.png');return summary is not None
if __name__=='__main__':
 while True:
  if render():break
  time.sleep(30)
