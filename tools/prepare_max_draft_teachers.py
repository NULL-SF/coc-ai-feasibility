"""Turn verified successful armies into legal planning-stage supervision.

Preserve every original type-list and equipment-slot order, and require the
rebuilt normalized plan to equal the actually verified native plan exactly.
No levels are model outputs, and no validation/test examples are used.
"""
import json,gzip,pickle,time
from pathlib import Path
from training.spatial_draft import DraftBuilder
from coc_battle import validate_army_plan
from coc_battle.spatial import COUNTS
ROOT=Path('runs/attack-model-research-20261119-max');CORPUS=ROOT/'corpus427'
def draft_steps(scenario,profile,plan):
 target=validate_army_plan(plan,profile);builder=DraftBuilder(scenario,profile);gear={r['hero_type_id']:r['item_type_ids'] for r in target['equipment']};steps=[]
 limit=sum(r['count'] for g in ('army','spells','heroes','reinforcements') for r in target[g])+2*len(target['heroes'])+1
 while not builder.done:
  if len(steps)>=limit:raise RuntimeError('Verified plan failed finite legal reconstruction')
  observation=builder.observation();resources=observation['resources'];pending=next((r for r in resources if r['draft_group']=='equipment'),None)
  if pending:
   hero=pending['hero_type_id'];ident=gear[hero][len(builder.gear.get(hero,[]))];ri=next(i for i,r in enumerate(resources) if r['draft_group']=='equipment' and r['type_id']==ident);ci=0
  else:
   desired=next(((g,r) for g in ('heroes','army','spells','reinforcements') for r in target[g] if builder.selected[g].get(r['type_id'],0)<r['count']),None)
   if desired is None:ri=next(i for i,r in enumerate(resources) if r['draft_group']=='finish');ci=0
   else:
    group,item=desired;ri=next(i for i,r in enumerate(resources) if r['draft_group']==group and r['type_id']==item['type_id']);remaining=item['count']-builder.selected[group].get(item['type_id'],0);ci=max(i for i,n in enumerate(COUNTS) if n<=remaining and resources[ri]['count_mask'][i])
  action=dict(resource=ri,count_index=ci);steps.append(dict(observation=observation,action=action));builder.apply(observation,action)
 rebuilt=builder.plan()
 if rebuilt!=target:raise RuntimeError('Planning supervision changed verified army ordering or equipment slots')
 return steps

def main():
 outcomes=json.loads((CORPUS/'results.json').read_text());positive={r['index'] for r in outcomes if r['stars']==3};teachers=[];began=time.monotonic()
 for index in sorted(positive):
  with gzip.open(CORPUS/f'teacher-{index:03d}.pkl.gz','rb') as f:record=pickle.load(f)
  case=record['case'];steps=draft_steps(case['scenario'],case['profile'],record['episode']['plan']);teachers.append(dict(case=case,plan=record['episode']['plan'],draft_steps=steps,native_stars=record['episode']['stars'],native_damage=record['episode']['damage']));print(case['entry']['id'],len(steps),flush=True)
 path=CORPUS/'draft-teachers.pkl.gz';temp=path.with_suffix('.tmp')
 with gzip.open(temp,'wb',compresslevel=2) as f:pickle.dump(teachers,f,protocol=pickle.HIGHEST_PROTOCOL)
 temp.replace(path);summary=dict(state='complete',maps=len(teachers),draft_decisions=sum(len(t['draft_steps']) for t in teachers),exact_plan_and_equipment_order_preserved=True,scope='TRAIN only; legal planning observations/actions reconstruct independently native-verified max-level three-star armies. Supervised data preparation, not a neural policy result or on-policy PPO rollout.',wall_seconds=time.monotonic()-began);(CORPUS/'draft-supervision-summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
