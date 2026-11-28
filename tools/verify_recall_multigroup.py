"""Native multi-group/source Recall and capacity edge cases."""
import json
from pathlib import Path
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from tools.verify_unified_native import choose
from tools.host_bionic_service import HostBionicService
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from original_data_catalog import record,level_value
OUT=Path('runs/full-discussion-audit-20261123')
def act(b,op,**kw):
 o=b.observation();return b.apply(o,choose(o,op,**kw))
def group_leaves(b):return [a for a in b.observation()['legal_actions'] if a['choices'][0]['value']=='redeploy_recalled']
def visible_count(b,env):
 n=env.policy_state();ids={u['id'] for g in n['recalled_groups'] for u in g['units']};raw=b.observer.build(env.frame,n)
 for ident in {u['data'] for g in n['recalled_groups'] for u in g['units']}:
  expected=sum(u['data']==ident and u.get('team')==0 and u['id'] not in ids for u in n['entities'])
  assert sum(u['type_id']==ident and u.get('team')==0 and u['category']=='unit' for u in raw['entities'])==expected
 return n

def main():
 s,_=make_task();p=permanent_attack_profile(18);rows=[]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env:
  for donated in (False,True):
   plan=dict(army=[dict(type_id=4000000,count=8)],spells=[dict(type_id=26000053,count=1 if donated else 3)])
   if donated:plan['reinforcements']=[dict(type_id=26000053,count=1)]
   b=UnifiedBattle(env,s,p,plan)
   act(b,'deploy_troop',resource=4000000,quantity=4,position=(1,15));act(b,'deploy_troop',resource=4000000,quantity=4,position=(1,35))
   act(b,'cast_spell',resource=26000053,source='army',position=(1,15));act(b,'cast_spell',resource=26000053,source='donated' if donated else 'army',position=(1,35));act(b,'wait',quantity=100)
   groups=visible_count(b,env)['recalled_groups'];assert len(groups)==2,groups
   assert len(group_leaves(b))==2
   assert {g['source'] for g in groups}==({'army','donated'} if donated else {'army'})
   ids={u['id'] for g in groups for u in g['units']};assert len(ids)==8,groups
   g=groups[0];stale=b.observation();old=choose(stale,'redeploy_recalled',source=g['source'],group=g['index'])
   act(b,'redeploy_recalled',source=g['source'],group=g['index'],position=(1,24))
   assert len(group_leaves(b))==1
   try:b.apply(stale,old)
   except ValueError:pass
   else:raise AssertionError('Stale recalled-group action accepted')
   if not donated:
    act(b,'wait',quantity=20);act(b,'cast_spell',resource=26000053,source='army',position=(1,24));act(b,'wait',quantity=100)
    assert len(visible_count(b,env)['recalled_groups'])==2
    assert ids=={u['id'] for g in env.policy_state()['recalled_groups'] for u in g['units']}
   while env.policy_state()['recalled_groups']:
    g=env.policy_state()['recalled_groups'][0];act(b,'redeploy_recalled',source=g['source'],group=g['index'],position=(1,24))
   assert not group_leaves(b)
   assert ids<={u['id'] for u in env.policy_state()['entities']}
   rows.append(dict(name='mixed_banks' if donated else 'multiple_groups_repeat_recall',passed=True,groups=groups,commands=env.command_log));print(rows[-1]['name'],'passed',flush=True)
  plan=dict(army=[dict(type_id=4000013,count=6)],heroes=[dict(type_id=28000001,count=1)],pets=[dict(hero_type_id=28000001,pet_type_id=73000003)],spells=[dict(type_id=26000053,count=1)])
  b=UnifiedBattle(env,s,p,plan);act(b,'deploy_troop',resource=4000013,quantity=6);act(b,'deploy_hero',resource=28000001);act(b,'cast_spell',resource=26000053,position=(1,24));act(b,'wait',quantity=100)
  groups=visible_count(b,env)['recalled_groups'];units=[u for g in groups for u in g['units']];assert units
  housing=lambda u:25 if u['data']//1000000==28 else 20 if u['data']//1000000==73 else int(level_value(record('characters',u['data']),u['level']-1,'HousingSpace','0'))
  used=sum(housing(u) for u in units);level=next(o['level'] for o in p['spells'] if o['type_id']==26000053);cap=int(level_value(record('spells',26000053),level-1,'RecallHousing'))
  assert used<=cap and len(units)<8,(used,cap,units)
  rows.append(dict(name='recall_capacity_and_native_priority',passed=True,housing_used=used,capacity=cap,hero_selected=any(u['data']==28000001 for u in units),units=units,commands=env.command_log));print(rows[-1]['name'],used,cap,'hero',rows[-1]['hero_selected'],flush=True)
 (OUT/'recall-multigroup.json').write_text(json.dumps(dict(passed=True,cases=rows),indent=2)+'\n')
if __name__=='__main__':main()
