import unittest
from copy import deepcopy
import numpy as np
from coc_battle.spatial import SpatialObserver
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from coc_battle import compile_army_plan
from original_deployment_actions import validate_kind
from reinforcement_selection import deployment_selection, deployment_lock, validate_sequence
from level_configuration import prepare

class ReinforcementSelectionTests(unittest.TestCase):
 def setUp(self):
  self.base,_=make_task();self.profile=permanent_attack_profile(18)
 def scenario(self,reinforcements=(),siege=False):
  return compile_army_plan(self.base,self.profile,dict(army=[dict(type_id=4000000,count=1)]+([dict(type_id=4000051,count=1)] if siege else []),reinforcements=list(reinforcements)))
 def test_flag_requires_troops_and_no_machine(self):
  for donations,allowed in (([],False),([dict(type_id=26000000,count=1)],False),([dict(type_id=4000000,count=1)],True)):
   s=self.scenario(donations);self.assertEqual(deployment_selection(s)['flag'],allowed)
   if allowed:validate_kind(dict(kind='reinforcement',data=16000000),s)
   else:
    with self.assertRaises(ValueError):validate_kind(dict(kind='reinforcement',data=16000000),s)
 def test_own_and_donated_siege_offer_flag_and_preserve_cargo(self):
  for own in (True,False):
   s=self.scenario([dict(type_id=4000000,count=1)]+([] if own else [dict(type_id=4000051,count=1)]),siege=own)
   self.assertEqual(deployment_selection(s),dict(siege_id=4000051,flag=True))
   self.assertTrue(any(x['id']==4000000 for x in s['attacker']['alliance_units']))
   validate_kind(dict(kind='siege',data=4000051,source='army' if own else 'donated'),s)
   validate_kind(dict(kind='reinforcement',data=16000000),s)
 def test_actor_flag_mask_locks_after_successful_siege(self):
  for machine in (False,True):
   observer=object.__new__(SpatialObserver);observer.scenario=self.scenario([dict(type_id=4000000,count=1)],siege=machine)
   observer.wait_ticks=(8,);observer.command_history=[]
   item=dict(kind='troop',source='donated',remaining=1,selected=1,type_id=4000000,type_index=1,features=[0.]*12)
   for used in (False,True):
    if used and machine:observer.command_history=[dict(result=0,data=4000051,kind='siege')]
    actions=observer._resources([item],[],np.ones((2,2),bool),dict(ended=False),{})
    self.assertEqual(any(a['kind']=='reinforcement' for a in actions),not (used and machine))
 def test_lock_requires_success_and_handles_both_orders(self):
  s=self.scenario([dict(type_id=4000000,count=1)],siege=True)
  flag=dict(kind='reinforcement',data=16000000);siege=dict(kind='siege',data=4000051)
  for first,second in ((flag,siege),(siege,flag)):
   for code in (-1,-2,1):
    history=[dict(first,result=code)]
    self.assertIsNone(deployment_lock(history));validate_sequence([second],s,history)
   history=[dict(first,result=0)]
   self.assertIsNotNone(deployment_lock(history))
   for a in (flag,siege):
    with self.assertRaises(ValueError):validate_sequence([a],s,history)
   with self.assertRaises(ValueError):validate_sequence([first,second],s)
   with self.assertRaises(ValueError):validate_sequence([first,first],s)
 def test_unload_does_not_restore_flag_and_troop_alias_locks(self):
  s=self.scenario([dict(type_id=4000000,count=1)],siege=True)
  history=[dict(kind='troop',data=4000051,result=0),dict(kind='unload',data=4000051,result=0)]
  with self.assertRaises(ValueError):validate_sequence([dict(kind='reinforcement',data=16000000)],s,history)
 def test_hero_mode_validation_and_lock(self):
  s=self.scenario();s['heroes']=[dict(data=28000002,count=1,level=1)]
  a=dict(kind='hero_mode',data=28000002,mode=1)
  validate_kind(a,s);validate_sequence([a],s,[])
  validate_sequence([a],s,[dict(kind='troop',data=4000000,result=0)])
  validate_sequence([a],s,[dict(kind='hero',data=28000002,result=-1)])
  with self.assertRaises(ValueError):validate_sequence([a],s,[dict(kind='hero',data=28000002,result=0)])
  with self.assertRaises(ValueError):validate_sequence([dict(kind='hero',data=28000002),a],s)
  for changes in (dict(mode=True),dict(mode=2),dict(data=28000000)):
   with self.assertRaises(ValueError):validate_kind(dict(a,**changes),s)
 def test_authoring_rejects_two_machines(self):
  s=self.scenario([dict(type_id=4000051,count=1)])
  with self.assertRaises(ValueError):prepare(s,selection=dict(army=[dict(data=4000000,count=1,level=1),dict(data=4000051,count=1,level=1)]))
if __name__=='__main__':unittest.main()
