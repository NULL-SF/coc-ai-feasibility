"""Native transport/recall boundaries without rewriting combat rules."""
import json
from pathlib import Path
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from tools.verify_unified_native import choose,perform
from tools.host_bionic_service import HostBionicService
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
OUT=Path('runs/reinforcement-recall-audit-20261123')
def act(b,op,**kw):
 o=b.observation();return b.apply(o,choose(o,op,**kw))
def ops(b):return {a['choices'][0]['value'] for a in b.observation()['legal_actions']}
def main():
 s,_=make_task();p=permanent_attack_profile(18);rows=[]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env:
  for case in ('siege_immunity','released_castle','hero_unused_skill','donated_spell_own_troops','mixed_troops'):
   plan=dict(army=[dict(type_id=4000000,count=1)],spells=[dict(type_id=26000053,count=1)])
   if case=='hero_unused_skill':plan.update(heroes=[dict(type_id=28000001,count=1)],pets=[dict(hero_type_id=28000001,pet_type_id=73000003)],equipment=[dict(hero_type_id=28000001,item_type_ids=[90000002,90000003])])
   else:plan.update(reinforcements=[dict(type_id=4000000,count=3),dict(type_id=4000051,count=1)])
   if case=='donated_spell_own_troops':plan=dict(army=[dict(type_id=4000000,count=3)],reinforcements=[dict(type_id=26000053,count=1)])
   if case=='mixed_troops':plan=dict(army=[dict(type_id=4000000,count=3)],spells=[dict(type_id=26000053,count=1)],reinforcements=[dict(type_id=4000001,count=3)])
   b=UnifiedBattle(env,s,p,plan)
   if case=='hero_unused_skill':act(b,'deploy_hero',resource=28000001)
   elif case in ('donated_spell_own_troops','mixed_troops'):
    act(b,'deploy_troop',resource=4000000,quantity=3)
    if case=='mixed_troops':act(b,'deploy_reinforcements')
    act(b,'wait',quantity=100)
   else:
    act(b,'deploy_siege',resource=4000051)
    if case=='released_castle':act(b,'unload_siege');act(b,'wait',quantity=100)
   data=28000001 if case=='hero_unused_skill' else 4000051 if case=='siege_immunity' else 4000000
   units=[u for u in env.policy_state()['entities'] if u['data']==data and u.get('team')==0];assert units,(case,env.command_log)
   xy=(sum(u['x_raw'] for u in units)/len(units)/512,sum(u['y_raw'] for u in units)/len(units)/512)
   act(b,'cast_spell',resource=26000053,position=xy);act(b,'wait',quantity=100)
   before=env.policy_state();groups=before['recalled_groups'];ids={u['id'] for g in groups for u in g['units']}
   overlap=[u for u in before['entities'] if u['id'] in ids]
   raw=b.observer.build(env.frame,before)
   for ident in {u['data'] for g in groups for u in g['units']}:
    expected=sum(u['data']==ident and u.get('team')==0 and u['id'] not in ids for u in before['entities'])
    observed=sum(u['type_id']==ident and u.get('team')==0 and u['category']=='unit' for u in raw['entities'])
    assert expected==observed,(case,ident,expected,observed)
   if case=='siege_immunity':assert not groups,groups
   else:
    assert groups,case
    assert all(g['source']==('donated' if case=='donated_spell_own_troops' else 'army') for g in groups),groups
    if case=='mixed_troops':assert {4000000,4000001}<={u['data'] for g in groups for u in g['units']},groups
    while env.policy_state()['recalled_groups']:
     g=env.policy_state()['recalled_groups'][0];act(b,'redeploy_recalled',source=g['source'],group=g['index'])
    after=env.policy_state();assert ids<={u['id'] for u in after['entities']}
    assert 'redeploy_recalled' not in ops(b)
    if case=='released_castle':assert not ({'deploy_siege','deploy_reinforcements'}&ops(b))
    elif case=='hero_unused_skill':
     checks=[]
     for wait in (0,1,8,60):
      if wait:act(b,'wait',quantity=wait)
      st=env.policy_state();checks.append(dict(wait=wait,heroes=[u for u in st['entities'] if u['data']==28000001],operations=sorted(ops(b))))
     (OUT/'hero-unused-readiness.json').write_text(json.dumps(checks,indent=2)+'\n')
     assert 'activate_hero_ability' in ops(b)
     assert 'deploy_hero' not in ops(b)
     assert not any(u.get('ability_used') for u in st['entities'] if u['data']==28000001),checks
   rows.append(dict(case=case,passed=True,groups=groups,recalled_also_in_entity_manager=overlap,commands=env.command_log));print(case,'passed',flush=True)
 (OUT/'edges.json').write_text(json.dumps(dict(passed=True,cases=rows),indent=2)+'\n')
if __name__=='__main__':main()
