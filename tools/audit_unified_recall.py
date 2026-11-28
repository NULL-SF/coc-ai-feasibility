"""Real Recall on hero+pet and donated units, checking persistent controls."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from tools.verify_unified_native import choose,perform
from tools.host_bionic_service import HostBionicService
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile


def main():
 out=ROOT/'runs/unified-tick-v2-20261122';s,_=make_task();p=permanent_attack_profile(18);rows=[]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env:
  for case in ('hero_pet_used_skill','donated'):
   plan=dict(army=[dict(type_id=4000000,count=1)],spells=[dict(type_id=26000053,count=1)])
   if case=='hero_pet_used_skill':
    plan.update(heroes=[dict(type_id=28000001,count=1)],pets=[dict(hero_type_id=28000001,pet_type_id=73000003)],equipment=[dict(hero_type_id=28000001,item_type_ids=[90000002,90000003])])
   else:plan.update(reinforcements=[dict(type_id=4000000,count=3)])
   b=UnifiedBattle(env,s,p,plan)
   if case=='hero_pet_used_skill':perform(b,[('deploy_hero',dict(resource=28000001)),('activate_hero_ability',dict(resource=28000001))],wait=16)
   else:perform(b,[('deploy_reinforcements',{})],wait=16)
   data=28000001 if case=='hero_pet_used_skill' else 4000000
   units=[u for u in env.policy_state()['entities'] if u.get('team')==0 and u['data']==data];assert units
   xy=(sum(u['x_raw'] for u in units)/len(units)/512,sum(u['y_raw'] for u in units)/len(units)/512)
   o=b.observation();b.apply(o,choose(o,'cast_spell',resource=26000053,position=xy))
   for delay in range(120):
    groups=env.policy_state()['recalled_groups']
    if groups:break
    perform(b,[],wait=1)
   assert groups,case
   if case=='hero_pet_used_skill':assert {28000001,73000003}<={u['data'] for g in groups for u in g['units']},groups
   before=[dict(g) for g in groups];ids={u['id'] for g in groups for u in g['units']}
   while env.policy_state()['recalled_groups']:
    group=env.policy_state()['recalled_groups'][0];o=b.observation()
    b.apply(o,choose(o,'redeploy_recalled',source=group['source'],group=group['index']))
   observed=env.policy_state();assert ids<={u['id'] for u in observed['entities']},(ids,observed)
   o=b.observation();operations={x['choices'][0]['value'] for x in o['legal_actions']}
   if case=='hero_pet_used_skill':
    assert 'deploy_hero' not in operations and 'activate_hero_ability' not in operations,operations
    hero=next(u for u in observed['entities'] if u['data']==28000001 and u.get('team')==0);assert hero['ability_used'] and not hero['ability_ready'],hero
   else:assert 'deploy_reinforcements' not in operations,operations
   row=dict(case=case,passed=True,recall_delay_ticks=delay,groups=before,same_objects=True,operations_after=sorted(operations));rows.append(row);print(json.dumps(row),flush=True)
 (out/'recall-audit.json').write_text(json.dumps(dict(passed=True,results=rows),indent=2)+'\n')
if __name__=='__main__':main()
