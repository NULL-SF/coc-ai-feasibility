"""One-shot local comparison after a recorded training observation window."""
import json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
from collections import defaultdict

ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
OUT=ROOT/'grpo-one-hour-comparison-20261120'
def write(name,value):
 p=OUT/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(p)

def main():
 plan=json.loads((OUT/'plan.json').read_text())
 while time.time()<plan['due']:
  write('progress.json',dict(state='waiting',updated=time.time(),due=plan['due'],remaining_seconds=max(0,plan['due']-time.time())))
  time.sleep(min(30,max(.1,plan['due']-time.time())))
 shutil.copy2(ROOT/'hybrid-grpo-fresh-nokl-20261120/latest.pt',OUT/'grpo-after.pt')
 import torch
 after=torch.load(OUT/'grpo-after.pt',map_location='cpu',weights_only=False)
 plan['checkpoints']['grpo-after.pt']=dict(label='GRPO 一小时后',version=after['version'],batch_battles=after['config']['batch_battles'],training_battles=after['version']*after['config']['batch_battles'])
 write('plan.json',plan);write('progress.json',dict(state='evaluating',updated=time.time(),due=plan['due']))
 candidates=[str(OUT.relative_to(ROOT)/name) for name in plan['checkpoints']]
 command=[sys.executable,'-u','-m','tools.evaluate_tactical_candidates','--output',str(OUT.relative_to(ROOT)/'frozen'),'--catalog',plan['catalog'],'--device','cuda:2','--workers','8','--repeats','4','--splits','train','validation','--candidates',*candidates]
 with (OUT/'evaluation.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
 results=json.loads((OUT/'frozen/results.json').read_text());common=set(plan['common_train_ids']);extra=set(plan['added_train_ids']);groups=[]
 for name,meta in plan['checkpoints'].items():
  candidate=str(OUT.relative_to(ROOT)/name)
  for cohort in ['common18','added3','all21','validation6']:
   rows=[r for r in results if r['candidate']==candidate and (r['layout_id'] in common if cohort=='common18' else r['layout_id'] in extra if cohort=='added3' else r['split']=='train' if cohort=='all21' else r['split']=='validation')]
   groups.append(dict(checkpoint=name,label=meta['label'],version=meta['version'],training_battles=meta['training_battles'],cohort=cohort,cases=len(rows),three_stars=sum(r['stars']==3 for r in rows),three_star_rate=sum(r['stars']==3 for r in rows)/len(rows),mean_damage=sum(r['damage'] for r in rows)/len(rows),mean_stars=sum(r['stars'] for r in rows)/len(rows)))
 paired=[]
 for cohort in ['common18','added3','all21','validation6']:
  by_name={g['checkpoint']:g for g in groups if g['cohort']==cohort};end=by_name['grpo-after.pt']
  for name in ['ppo.pt','grpo-before.pt']:
   base=by_name[name];paired.append(dict(cohort=cohort,baseline=base['label'],damage_delta=end['mean_damage']-base['mean_damage'],three_star_percentage_point_delta=100*(end['three_star_rate']-base['three_star_rate'])))
 report=dict(state='complete',updated=time.time(),due=plan['due'],groups=groups,comparisons=paired,scope='Frozen policies,4paired repetitions per layout. Primary comparison on shared18TRAIN;new3TRAIN and6validation reported separately. Training budgets/initialization differ:performance comparison,not an algorithm-only causal ablation.')
 write('summary.json',report);write('progress.json',report)

if __name__=='__main__':
 try:os.nice(10);main()
 except BaseException:
  write('progress.json',dict(state='failed',updated=time.time(),error=traceback.format_exc()));raise
