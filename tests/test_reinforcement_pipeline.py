import unittest,json
from pathlib import Path
from copy import deepcopy
from training.layout_tasks import attack_profile
from coc_battle import validate_attack_options,validate_army_plan,compile_army_plan,attack_options_from_scenario
from coc_battle.spatial import SpatialObserver,native_actions
from training.spatial_draft import DraftBuilder
from full_configuration import choices
from level_configuration import castle_options,sync_castle
from original_deployment_actions import validate_kind
from training.curriculum import make_task

def fixture():
 s,_=make_task();s['attacker']['town_hall_lvl']=10
 p=attack_profile(11);o=castle_options(choices(11),7);p['castle_level']=7;p['capacities'].update(reinforcement_housing=35,reinforcement_siege_count=1,reinforcement_spell_housing=2);p['reinforcements']=[dict(type_id=x['data'],level=x['level'],available_count=None) for x in o['reinforcements'] if x['data'] in (4000005,4000062,26000002)];p=validate_attack_options(p)
 plan=dict(schema_version='coc-army-plan-v1',army=[dict(type_id=4000059,count=8),dict(type_id=4000005,count=4)],spells=[dict(type_id=26000002,count=3),dict(type_id=26000005,count=5)],heroes=[],equipment=[],reinforcements=[dict(type_id=4000005,count=7),dict(type_id=4000062,count=1),dict(type_id=26000002,count=1)])
 return s,p,plan
class ReinforcementPipelineTests(unittest.TestCase):
 def test_independent_capacity_and_level_round_trip(self):
  s,p,plan=fixture();c=compile_army_plan(s,p,plan)
  self.assertEqual([c['attacker'][k] for k in ['castle_used','castle_used_sp','castle_used_sm']],[35,2,1]);q=attack_options_from_scenario(c);self.assertEqual(q['capacities']['reinforcement_spell_housing'],2);self.assertEqual(next(r['level'] for r in q['reinforcements'] if r['type_id']==26000002),6)
 def test_overflows_cannot_borrow_from_other_capacity(self):
  s,p,plan=fixture()
  for ident in [4000005,4000062,26000002]:
   q=deepcopy(plan);next(r for r in q['reinforcements'] if r['type_id']==ident)['count']+=1
   with self.assertRaises(ValueError):validate_army_plan(q,p)
  q=deepcopy(plan);q['spells'][0]['count']+=1
  with self.assertRaises(ValueError):validate_army_plan(q,p)
 def test_receiving_castle_controls_level_not_own_lab(self):
  s,p,plan=fixture();q=deepcopy(p);next(r for r in q['reinforcements'] if r['type_id']==26000002)['level']=7
  with self.assertRaises(ValueError):validate_attack_options(q)
  self.assertEqual(next(r['level'] for r in p['spells'] if r['type_id']==26000002),5)
 def test_draft_donated_spell_uses_separate_budget(self):
  s,p,plan=fixture();b=DraftBuilder(s,p)
  for group,ident in [('army',4000059),('reinforcements',26000002)]:
   o=b.observation();ri=next(i for i,r in enumerate(o['resources']) if r['draft_group']==group and r['type_id']==ident);b.apply(o,dict(resource=ri,count_index=0))
  self.assertEqual(b.used['reinforcement_spell_housing'],2);self.assertEqual(b.used['reinforcement_housing'],0);self.assertEqual(b.used['spell_housing'],0)
  self.assertFalse(any(r.get('draft_group')=='reinforcements' and r['type_id']==26000002 for r in b.observation()['resources']))
 def test_owned_and_donated_spell_cards_remain_distinct(self):
  s,p,plan=fixture();c=compile_army_plan(s,p,plan);observer=SpatialObserver(c,p);frame=dict(step=0,ended=False,destruction=0,inventory=[dict(data=26000002,count=3,level=5)]);native=dict(observation_step=0,entities=[],deployment_mask=[1]*2500,donations=[dict(data=r['type_id'],count=r['count'],level=next(o['level'] for o in p['reinforcements'] if o['type_id']==r['type_id'])) for r in plan['reinforcements']],reinforcement_ready=True);o=observer.build(frame,native);rs=[r for r in o['resources'] if r['kind']=='spell' and r['type_id']==26000002];self.assertEqual({(r['source'],r['level']) for r in rs},{('army',5),('donated',6)});i=next(i for i,r in enumerate(o['resources']) if r['kind']=='spell' and r.get('source')=='donated');cmd=native_actions(o,dict(resource=i,count_index=0,cell=100))[0];self.assertEqual(cmd['source'],'donated');validate_kind(cmd,c)
 def test_defender_cannot_receive_spells(self):
  s,p,plan=fixture();s['defender']['alliance_units']=[dict(id=26000002,lvl=4,cnt=1)]
  with self.assertRaises(ValueError):sync_castle(s,'defender',dict(troops=35,siege=1,donated_spells=2))
 def test_reinforced_accounts_use_recipient_castle_rules(self):
  from training.layout_tasks import reinforced_attack_profile
  for th in range(1,19):
   p=reinforced_attack_profile(th);o=castle_options(choices(th),p['castle_level'])
   self.assertEqual(p['capacities']['reinforcement_spell_housing'],o['capacities']['donated_spells'])
   self.assertEqual({r['type_id']:r['level'] for r in p['reinforcements']},{r['data']:r['level'] for r in o['reinforcements']})
 def test_original_no_castle_profiles_still_have_no_donations(self):
  p=attack_profile(11);self.assertEqual(p['reinforcements'],[]);self.assertEqual(p['capacities']['reinforcement_spell_housing'],0)
if __name__=='__main__':unittest.main()
