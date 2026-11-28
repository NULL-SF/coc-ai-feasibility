import unittest
from copy import deepcopy
import numpy as np
import torch
from coc_battle.spatial import SpatialObserver,native_actions,SIZE,SCHEMA
from training.curriculum import make_task
from training.spatial_models import SharedSpatialPolicy
from native_coordinates import world_to_raw,raw_to_world
class NativeCoordinatesTests(unittest.TestCase):
 def test_raw_units_are_not_cropped_or_rescaled(self):
  for raw in [-32768,-1,0,1,255,256,511,512,24320,24832,25344,25599,25600,65536]:
   self.assertEqual(world_to_raw(raw_to_world(raw)),raw)
  self.assertEqual(world_to_raw(.5/512),1)
  self.assertEqual(world_to_raw(2.5/512),3)
  self.assertEqual(world_to_raw(-.5/512),0)
 def fixture(self):
  s,p=make_task();f=dict(step=0,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)])
  return SpatialObserver(s,p).build(f,dict(observation_step=0,entities=[],deployment_mask=[1]*2500,map_size=[50,50],raw_bounds=[25600,25600]))
 def test_outer_native_tiles_reach_actions_and_backbone(self):
  torch.set_num_threads(1);o=self.fixture();self.assertEqual(SIZE,50);self.assertEqual(o['grid'].shape[-2:],(50,50))
  ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='troop')
  for x,y in [(0,0),(48,0),(49,0),(0,49),(49,49)]:
   action=native_actions(o,dict(resource=ri,count_index=0,cell=y*50+x))[0]
   self.assertEqual([world_to_raw(action['x']),world_to_raw(action['y'])],[x*512+256,y*512+256])
  model=SharedSpatialPolicy();_,maps=model.backbone.forward_batch([o]);self.assertEqual(maps.shape[-2:],(50,50))
  old=deepcopy(o);old['grid']=old['grid'][:,:48,:48];old['schema_version']='coc-spatial-input-v1'
  for r in old['resources']:
   if r['spatial']:r['position_mask']=r['position_mask'][:48,:48]
  _,maps=model.backbone.forward_batch([old]);self.assertEqual(maps.shape[-2:],(48,48))
 def test_unknown_native_extent_is_never_silently_cropped(self):
  s,p=make_task()
  with self.assertRaisesRegex(ValueError,'never crop'):
   SpatialObserver(s,p).build(dict(step=0,ended=False,destruction=0,inventory=[]),dict(entities=[],deployment_mask=[1]*2500,map_size=[51,50]))
