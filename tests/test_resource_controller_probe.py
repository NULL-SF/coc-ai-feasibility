import unittest
import torch
from training.resource_controller_probe import MatchedResourceController,FeedForwardMemory
from training.resource_sequence import ResourceSequenceActor
from training.spatial_models import SharedSpatialPolicy
from training.curriculum import make_task
from coc_battle.spatial import SpatialObserver

class ControllerProbeTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_capacity_and_context_controls(self):
  a=MatchedResourceController('ff-dynamic');b=MatchedResourceController('ff-context');c=MatchedResourceController('gru-context')
  self.assertEqual(a.trainable_parameters(),b.trainable_parameters())
  self.assertLess(abs(c.trainable_parameters()-b.trainable_parameters())/b.trainable_parameters(),.002)
  x=torch.randn(3,256);z=torch.randn(3,256);p=torch.randn(3,56)
  torch.testing.assert_close(a.inputs(x,z,p),a.inputs(x,z*3,p*2))
  self.assertFalse(torch.equal(b.inputs(x,z,p),b.inputs(x,z*3,p*2)))
  self.assertFalse(any(p.requires_grad for p in a.cell_query_delta.parameters()))
 def test_feedforward_does_not_use_hidden_history(self):
  m=FeedForwardMemory();x=torch.randn(2,4,568)
  a,_=m(x);b,_=m(x,torch.randn(1,2,128));torch.testing.assert_close(a,b)
 def test_zero_adapter_preserves_source_private_rng_and_actions(self):
  torch.manual_seed(17);model=SharedSpatialPolicy();s,p=make_task();obs=SpatialObserver(s,p).build(dict(step=0,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)]),dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
  for variant in ('ff-dynamic','ff-context','gru-context'):
   actor=ResourceSequenceActor(model.combat,MatchedResourceController(variant))
   for seed in range(12):
    a=torch.Generator().manual_seed(seed);b=torch.Generator().manual_seed(seed)
    original=model.combat.act_batch([obs],generators=[a])[0];candidate=actor.act_batch([obs],generators=[b])[0]
    self.assertEqual(original[0],candidate[0]);self.assertTrue(torch.equal(a.get_state(),b.get_state()))
    self.assertAlmostEqual(original[1],candidate[1],places=5)

if __name__=='__main__':unittest.main()
