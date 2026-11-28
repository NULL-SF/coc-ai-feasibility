import unittest
import json
from pathlib import Path
import coc_battle
from scenario_visual_resources import resource_paths,common_battle_swf_paths
class ReplayResourcesTest(unittest.TestCase):
 def test_complete_validation_donations_load(self):
  root=Path(__file__).resolve().parents[1]/'visualization/ai-replays'
  cases=list(root.glob('validation-th11-*.json'))
  self.assertEqual(len(cases),8)
  for path in cases:
   with self.subTest(replay=path.name):
    scenario=json.loads(path.read_text())['scenario']
    before=json.dumps(scenario,sort_keys=True)
    paths=resource_paths(scenario)
    self.assertTrue(paths)
    self.assertTrue(all(p.startswith(('sc/','sc3d/')) for p in paths))
    self.assertEqual(before,json.dumps(scenario,sort_keys=True))

 def test_capacity_replay_loads_automatic_common_assets(self):
  root=Path(__file__).resolve().parents[1]/'visualization/ai-replays'
  replay=json.loads((root/'capacity-th12-05cab16348dc0fe3a8d426e8.json').read_text())
  paths=set(resource_paths(replay['scenario']));common=set(common_battle_swf_paths())
  self.assertIn('sc/april25.sc',common)
  self.assertTrue(common.issubset(paths))
  self.assertNotIn('sc/chiefs_journey.sc',common)
