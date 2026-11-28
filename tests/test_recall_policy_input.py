"""Recall hand contents reach both scene memory and the conditional choice head."""
import unittest
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import torch
from coc_battle.entity_observation import node,public_definition
from coc_battle.entity_schema import attr
from coc_battle.unified_actions import token,command
from coc_battle.unified_battle import UnifiedBattle
from coc_battle.spatial import SpatialObserver
from training.unified_policy import UnifiedAttackPolicy
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.verify_unified_native import choose

class RecallPolicyInputTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1);torch.manual_seed(7);cls.model=UnifiedAttackPolicy().eval()
 def test_group_number_is_reference_contents_change_encoding(self):
  member=node(4000000,'unit',attributes=[attr('level',1),attr('hp',100),attr('max_hp',200)],children=[public_definition(4000000,1)])
  group=node(kind='resource',attributes=[attr('source',category='source:army'),attr('remaining_count',1)],children=[member])
  changed=deepcopy(group);changed['configuration'][0]['attributes'][1]=attr('hp',40)
  with torch.no_grad():
   a=self.model.token_embeddings([token('group',0,group)])[0]
   b=self.model.token_embeddings([token('group',99,group)])[0]
   c=self.model.token_embeddings([token('group',0,changed)])[0]
  torch.testing.assert_close(a,b,atol=0,rtol=0)
  self.assertFalse(torch.allclose(a,c,atol=1e-7,rtol=1e-7))
 def test_native_group_members_are_hand_and_choice_input(self):
  from coc_battle import compile_army_plan
  s,_=make_task();p=permanent_attack_profile(18)
  s=compile_army_plan(s,p,dict(heroes=[dict(type_id=28000001,count=1)]));s.update(policy_position_subdivisions=2,policy_native_positions=True,policy_input_encoding='typed-entities-v1')
  groups=[dict(source='army',index=3,units=[dict(id=11,data=28000001,level=110,hp_raw=100,max_hp_raw=200,ability_used=True,ability_ready=False)]),dict(source='donated',index=3,units=[dict(id=12,data=4000000,level=1,hp_raw=50,max_hp_raw=100)])]
  native=dict(command_budget=10,step=8,battle_remaining_seconds=180,command_limiter={},observation_step=8,entities=[],donations=[],hero_modes=[],recalled_groups=groups,deployment_mask=[1]*2500,deployment_mask_half=[1]*10000)
  env=SimpleNamespace(frame=dict(step=8,ended=False,inventory=[],destruction=0),initial_scenario=s,policy_state=lambda:native,command_log=[dict(kind='hero',data=28000001,result=0)])
  battle=UnifiedBattle.__new__(UnifiedBattle);battle.env=env;battle.observer=SpatialObserver(s,p);battle.plan={};battle.revision=0;battle.maximum_wait=2048
  o=battle.observation();leaves=[a for a in o['legal_actions'] if a['choices'][0]['value']=='redeploy_recalled'];self.assertEqual(len(leaves),2)
  for leaf in leaves:
   candidate=leaf['choices'][-1];self.assertEqual(candidate['field'],'group');self.assertEqual(candidate['value'],3)
   self.assertIn(candidate['node'],o['typed_entities']['resources'])
   member=candidate['node']['configuration'][0]
   keys={a['key'] for a in member['attributes']};self.assertTrue({'level','hp','max_hp'}<=keys)
   if leaf['execution']['source']=='army':self.assertIn('ability_used',keys)
   action=choose(o,'redeploy_recalled',source=leaf['execution']['source'],group=3)
   c=command(o,action)[0];self.assertEqual(c['kind'],'recall');self.assertEqual(c['group_index'],3);self.assertEqual(c['source'],leaf['execution']['source']);self.assertEqual(c['data'],0)
   self.assertFalse(leaf['field_active']['quantity']);self.assertTrue(leaf['field_active']['position'])
  # With two groups in the SAME container, the actual choice head must be
  # capable of selecting either group, not just resolving a scripted ID.
  groups[0]['index']=0;groups[1].update(source='army',index=1)
  two=battle.observation();two['legal_actions']=[x for x in two['legal_actions'] if x['choices'][0]['value']=='redeploy_recalled']
  for x in two['legal_actions']:
   x['position_mask']=np.zeros((100,100),bool);x['position_mask'][0,0]=True
  selected=set()
  with torch.no_grad():
   for seed in range(32):
    a,_,_,_=self.model.act(two,generator=torch.Generator().manual_seed(seed))
    c=command(two,a)[0];selected.add(c['group_index'])
    self.assertEqual(c['kind'],'recall');self.assertEqual(c['source'],'army')
    if len(selected)==2:break
  self.assertEqual(selected,{0,1})

if __name__=='__main__':unittest.main()
