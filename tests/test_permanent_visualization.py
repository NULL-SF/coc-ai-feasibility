"""Authoring and resource closure for permanent visual battle content."""
import unittest
import threading
import time
from copy import deepcopy
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from coc_battle import compile_army_plan
from level_configuration import prepare,configuration_choices
from scenario_visual_resources import resource_paths
from original_data_catalog import record,level_value
from resident_original_scene import bounded_scene_rebuild,ResidentResetTimeout

class PermanentVisualizationTests(unittest.TestCase):
 def setUp(self):
  s,_=make_task();self.profile=permanent_attack_profile(18)
  self.scenario=compile_army_plan(s,self.profile,dict(army=[dict(type_id=4000000,count=1)],heroes=[dict(type_id=28000002,count=1)]))
 def test_authoring_pet_and_flight_mode_roundtrip(self):
  s=prepare(self.scenario,selection=dict(pets=[dict(data=73000000,level=3)],pet_bindings=[dict(hero=28000002,pet=73000000)],hero_modes=[dict(id=28000002,cnt=1)]))
  self.assertEqual(s['attacker']['pets'],[28000002,73000000]);self.assertEqual(s['attacker']['pet_upgrades'],[dict(id=73000000,cnt=2)]);self.assertEqual(s['attacker']['hero_modes'],[dict(id=28000002,cnt=1)])
  self.assertEqual(prepare(s)['attacker']['pets'],s['attacker']['pets'])
 def test_pet_binding_requires_owner_and_unique_pet(self):
  for bindings in ([dict(hero=28000000,pet=73000000)],[dict(hero=28000002,pet=73000000)]*2):
   with self.assertRaises(ValueError):prepare(self.scenario,selection=dict(pets=[dict(data=73000000,level=1)],pet_bindings=bindings))
 def test_visual_assets_include_bound_pet(self):
  s=deepcopy(self.scenario);s['attacker'].update(pets=[28000002,73000000],pet_upgrades=[dict(id=73000000,cnt=0)])
  paths=resource_paths(s);self.assertTrue(any('lassi' in p.lower() for p in paths),paths)
 def test_authoring_catalog_contains_all_permanent_choices(self):
  opts=configuration_choices(self.scenario)
  self.assertEqual({x['data'] for x in opts['pets']},{x['type_id'] for x in self.profile['pets']})
  self.assertEqual(sum(x['super_troop'] for x in opts['army']),17)
  self.assertTrue(next(x for x in opts['heroes'] if x['data']==28000002)['has_alt_mode'])
 def test_default_defense_presets_keep_alternate_hero_slots(self):
  s=prepare(self.scenario,th=13)
  self.assertIn('m_defendingHero_2',s['layout']['heroFlags'][0])
  self.assertNotIn('m_defendingHero_0',s['layout']['heroFlags'][0])
 def test_stalled_reset_retires_component_and_reports_timeout(self):
  retired=threading.Event()
  def stalled():
   if not retired.wait(1):raise AssertionError('Reset was never retired')
   raise RuntimeError('Native script destroyed')
  with self.assertRaises(ResidentResetTimeout):bounded_scene_rebuild(stalled,retired.set,timeout=.02)
  self.assertTrue(retired.is_set())
 def test_completed_reset_cancels_retirement_and_keeps_native_errors(self):
  retired=threading.Event()
  self.assertEqual(bounded_scene_rebuild(lambda:42,retired.set,timeout=.02),42)
  time.sleep(.04);self.assertFalse(retired.is_set())
  def invalid():raise ValueError('bad input')
  with self.assertRaisesRegex(ValueError,'bad input'):bounded_scene_rebuild(invalid,retired.set)
if __name__=='__main__':unittest.main()
