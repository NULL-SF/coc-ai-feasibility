"""Inspect raw native half-tile PPO metrics and export shareable learning curves."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
RUN=ROOT/'native50-half-tile-best-baseline'
def main():
 rows=[json.loads(l) for l in (RUN/'metrics.jsonl').read_text().splitlines()]
 updates=[r for r in rows if r['event']=='update'];selected_index=next((i for i,r in enumerate(rows) if r['event']=='selected_checkpoint'),len(rows));valid=[r for r in rows[:selected_index] if r['event']=='validation']
 def smooth(values,n=5):return [sum(values[max(0,i-n+1):i+1])/len(values[max(0,i-n+1):i+1]) for i in range(len(values))]
 fig,axs=plt.subplots(3,2,figsize=(12,10),constrained_layout=True)
 x=[r['version'] for r in updates];vx=[r['version'] for r in valid]
 axs[0,0].plot(x,smooth([r['train_three_star_rate'] for r in updates]),label='TRAIN 5-update mean');axs[0,0].plot(vx,[r['three_star_rate'] for r in valid],'o-',label='Validation 8 layouts');axs[0,0].set(title='Three-star rate',ylim=(0,1));axs[0,0].legend()
 axs[0,1].plot(vx,[r['mean_damage'] for r in valid],'o-');axs[0,1].set(title='Validation destruction (%)',ylim=(0,100))
 for ax,key,label in [(axs[1,0],'value_loss','Critic loss'),(axs[1,1],'entropy','Action entropy')]:ax.plot(x,[r.get('combat',{}).get(key,float('nan')) for r in updates]);ax.set_title(label)
 axs[2,0].plot(x,[r['collection_seconds'] for r in updates],label='Sampling');axs[2,0].plot(x,[r['optimizer_seconds'] for r in updates],label='PPO');axs[2,0].set_title('Seconds per batch');axs[2,0].legend()
 axs[2,1].semilogy(x,[max(1e-9,r['initial_replay_max_abs_log_ratio']) for r in updates]);axs[2,1].set_title('Initial PPO replay max log-ratio error')
 for ax in axs.flat:ax.set_xlabel('Update');ax.grid(alpha=.2)
 fig.suptitle('Full-max TH11 EDrag | shared backbone + GRU | 0.5-tile positions')
 fig.savefig(RUN/'training-curves.png',dpi=160);fig.savefig(RUN/'training-curves.svg');plt.close(fig)
 valfiles=sorted(RUN.glob('validation-*.json'));layouts={}
 for f in valfiles:
  version=int(f.stem.split('-')[-1]);data=json.loads(f.read_text())
  for r in data['results']:layouts.setdefault(r['layout_id'],[]).append(dict(version=version,stars=r['stars'],damage=r['damage']))
 report=dict(ppo_updates=len(updates),version=max(x,default=0),train_battles=len(updates)*64,validation_evaluations=len(valid),last_training_three_star_rate=updates[-1]['train_three_star_rate'] if updates else None,rejected_commands=sum(r['rejected_commands'] for r in updates),max_replay_log_ratio_error=max((r['initial_replay_max_abs_log_ratio'] for r in updates),default=0),mean_sampling_seconds=float(np.mean([r['collection_seconds'] for r in updates])) if updates else None,mean_optimizer_seconds=float(np.mean([r['optimizer_seconds'] for r in updates])) if updates else None,validation=valid,per_validation_layout=layouts)
 (RUN/'training-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['validation','per_validation_layout']},indent=2))
def comparison():
 repeated=ROOT/'half-tile-final-repeated';greedy=ROOT/'half-tile-final-greedy'
 if not (repeated/'summary.json').exists() or not (greedy/'summary.json').exists():return
 sampled=json.loads((repeated/'summary.json').read_text());deterministic=json.loads((greedy/'summary.json').read_text())
 summary=json.loads((RUN/'summary.json').read_text());rows=[]
 candidates=[('tactical-control-long-baseline/imitation-096.pt','旧权重＋整格'),('native50-half-tile-best-baseline/initial.pt','同权重＋半格，训练前'),('native50-half-tile-best-baseline/best.pt','半格续训最优')]
 details=json.loads((repeated/'results.json').read_text());catalog=json.loads((ROOT/'th11-complete-catalog.json').read_text());full_ids={r['entry']['id'] for r in catalog['eligible'] if r['split']=='validation' and r['entry']['name'].startswith('TH11_')}
 for candidate,label in candidates:
  group={r['split']:r for r in sampled['groups'] if r['candidate']==candidate};g={r['split']:r for r in deterministic['groups'] if r['candidate']==candidate}
  full=[r for r in details if r['candidate']==candidate and r['layout_id'] in full_ids]
  rows.append(dict(label=label,candidate=candidate,train_rate=group['train']['three_star_rate'],train_three_stars=group['train']['three_stars'],train_cases=group['train']['cases'],validation_rate=group['validation']['three_star_rate'],validation_three_stars=group['validation']['three_stars'],validation_cases=group['validation']['cases'],validation_damage=group['validation']['mean_damage'],greedy_train_rate=g['train']['three_star_rate'],greedy_validation_rate=g['validation']['three_star_rate'],full_th11_validation_cases=len(full),full_th11_validation_three_stars=sum(r['stars']==3 for r in full)))
 result=dict(state='complete',selected_version=summary['selected_version'],rows=rows,protocol='Same35TRAIN/8validation source layouts;3 stochastic attacks each plus1greedy each, frozen policies, paired scenario/action RNG seeds. All use corrected native50 extent.7test untouched. Five full TH11 validation layouts additionally reported; overall includes one-building goblin map.',sources=[str(repeated/'summary.json'),str(greedy/'summary.json')])
 (RUN/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':
 main();comparison()

