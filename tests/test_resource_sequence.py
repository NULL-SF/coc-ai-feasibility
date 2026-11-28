import unittest
import torch
from training.spatial_models import SharedSpatialPolicy
from training.resource_sequence import ResourceSequenceHead,ResourceSequenceActor,action_token,TOKEN_SIZE
from training.curriculum import make_task
from coc_battle.spatial import SpatialObserver,native_actions
class ResourceSequenceTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(17)
 def observation(self):
  s,p=make_task();return SpatialObserver(s,p).build(dict(step=0,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)]),dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
 def test_full_and_incremental_sequence_memory_agree(self):
  p=ResourceSequenceHead();x=torch.randn(3,9,568);full,_=p.memory(x);h=None;rows=[]
  for i in range(9):
   y,h=p.memory(x[:,i:i+1],h);rows.append(y)
  torch.testing.assert_close(torch.cat(rows,1),full,atol=1e-6,rtol=1e-6)
 def test_context_control_and_zero_residual(self):
  p=ResourceSequenceHead();h=torch.randn(2,256);z=torch.randn(2,256);a=torch.randn(2,TOKEN_SIZE)
  self.assertEqual(p.inputs(h,z,a).shape,(2,568));self.assertEqual(float(p.resource_query(torch.randn(2,128)).abs().sum()),0)
  control=ResourceSequenceHead('dynamic-only');torch.testing.assert_close(control.inputs(h,z,a),control.inputs(h,z*2,a*3))
  self.assertFalse(torch.equal(p.inputs(h,z,a),p.inputs(h,z*2,a*3)))
 def test_actual_masks_and_incremental_actor_state(self):
  m=SharedSpatialPolicy();p=ResourceSequenceHead();o=self.observation();actor=ResourceSequenceActor(m.combat,p,greedy=True)
  action,lp,v,h=actor.act_batch([o])[0];native_actions(o,action);self.assertEqual(len(h),4);self.assertEqual(h[-1].shape,(1,TOKEN_SIZE))
  original,_,_,_=m.combat.act(o,greedy=True);self.assertEqual(action,original)
  action2,_,_,h2=actor.act_batch([o],[h])[0];native_actions(o,action2);self.assertEqual(h2[1].shape,(1,128))
