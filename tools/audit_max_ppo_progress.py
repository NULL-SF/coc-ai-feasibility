"""Outcome strata and optimization diagnostics, without training on validation."""
import json,time,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('runs/attack-model-research-20261119-max');STUDY=ROOT/'max-ppo'
def rows(path):
 try:raw=path.read_text().splitlines()
 except FileNotFoundError:return []
 out=[]
 for s in raw:
  try:out.append(json.loads(s))
  except json.JSONDecodeError:pass
 return out
def render():
 catalog=json.loads((ROOT/'catalog-max.json').read_text());ths={r['entry']['id']:r['entry']['townhall'] for r in catalog['eligible']};summary=[]
 fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
 for name in ['direct','resource-warmstart','structured-resource','capacity-control','direct-adaptive-kl','resource-warmstart-adaptive-kl']:
  d=STUDY/name;events=rows(d/'metrics.jsonl');u=[r for r in events if r['event']=='update'];ev=[]
  for p in sorted(d.glob('validation-*.json')):
   try:x=json.loads(p.read_text())
   except json.JSONDecodeError:continue
   rr=[r for r in x['results'] if ths[r['layout_id']]>=15];ev.append(dict(version=int(p.stem.split('-')[1]),three_star_rate=x['three_star_rate'],high_th_three_star=sum(r['stars']==3 for r in rr),high_th_cases=len(rr)))
  if u:
   xs=[r['version'] for r in u];axes[0,0].plot(xs,[r['optimizer_steps']/r['planned_optimizer_steps'] for r in u],label=name);axes[0,1].plot(xs,[r['draft']['entropy'] for r in u],label=name)
   summary.append(dict(name=name,actor_updates=len(u),median_optimizer_steps=statistics.median(r['optimizer_steps'] for r in u),planned_steps=u[0]['planned_optimizer_steps'],kl_stop_updates=sum(r['kl_early_stop'] for r in u),maximum_initial_replay_log_ratio=max(r['initial_replay_max_abs_log_ratio'] for r in u),last_critic_explained_variance=u[-1]['combat']['old_critic_explained_variance'],validation=ev))
  if ev:
   axes[1,0].plot([r['version'] for r in ev],[100*r['three_star_rate'] for r in ev],'o-',label=name,markersize=3);axes[1,1].plot([r['version'] for r in ev],[100*r['high_th_three_star']/r['high_th_cases'] for r in ev],'o-',label=name,markersize=3)
 axes[0,0].set(title='Realized PPO optimizer steps / planned steps',ylabel='Fraction',ylim=(0,1.05));axes[0,1].set(title='Draft action entropy',ylabel='Nats')
 axes[1,0].set(title='Full97 validation three-star rate',ylabel='Percent');axes[1,1].set(title='TH15-18 validation (30 layouts)',ylabel='Percent')
 for a in axes.flat:
  a.set_xlabel('PPO update');a.grid(alpha=.2)
  if a.lines:a.legend(fontsize=7)
 tmp=ROOT/'ppo-diagnostics-curves.tmp.png';fig.savefig(tmp,dpi=150);plt.close(fig);tmp.replace(ROOT/'ppo-diagnostics-curves.png')
 out=dict(updated=time.time(),results=summary,interpretation='Small replay errors support consistent current-policy likelihood reconstruction. Repeated KL early stopping measures update stability, not representational capacity. High-TH performance is reported independently from aggregate.');p=ROOT/'ppo-progress-audit.tmp.json';p.write_text(json.dumps(out,indent=2));p.replace(ROOT/'ppo-progress-audit.json');return out
if __name__=='__main__':render()
