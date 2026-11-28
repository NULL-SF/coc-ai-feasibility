"""Native-coordinate support, autoregressive likelihoods and shared gradients."""
import unittest
import numpy as np
import torch
from coc_battle.spatial import SpatialObserver,native_actions
from training.curriculum import make_task
from training.spatial_models import SharedSpatialPolicy

class NativePositionTests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1);s,p=make_task();s.update(policy_position_subdivisions=2,policy_native_positions=True)
  self.observer=SpatialObserver(s,p)
  self.obs=self.observer.build(dict(step=8,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)]),dict(observation_step=8,entities=[],deployment_mask=[1]*2500,deployment_mask_half=[1]*10000))
  self.ri=next(i for i,r in enumerate(self.obs['resources']) if r['kind']=='troop')
 def test_entire_native_axis_is_representable_without_rounding(self):
  # Cartesian product of these independently exhaustive axes covers 25600^2.
  decoded=[]
  for cell_x in range(100):
   for offset in range(256):
    a=native_actions(self.obs,dict(resource=self.ri,count_index=0,cell=cell_x,offset_x=offset,offset_y=0))[0]
    decoded.append(a['x']*512)
  self.assertEqual(decoded,list(range(25600)))
  a=native_actions(self.obs,dict(resource=self.ri,count_index=0,cell=9999,offset_x=255,offset_y=255))[0]
  self.assertEqual((a['x']*512,a['y']*512),(25599,25599))
  for bad in [-1,256,True,.5,None]:
   with self.assertRaises(ValueError):native_actions(self.obs,dict(resource=self.ri,count_index=0,cell=0,offset_x=bad,offset_y=0))
 def test_acting_replay_and_both_offset_gradients(self):
  m=SharedSpatialPolicy(native_positions=True);head=m.combat
  action=dict(resource=self.ri,count_index=0,cell=7300,offset_x=255,offset_y=17)
  scalar,_,_,_=head.evaluate(self.obs,action)
  fused,maps=m.backbone.forward_batch([self.obs]);hidden=head.memory(fused,torch.zeros_like(fused))
  lp,value,entropy=head.evaluate_encoded_batch([self.obs],[action],hidden,maps)
  self.assertTrue(torch.allclose(lp[0],scalar,atol=2e-5))
  (-lp.sum()).backward()
  for layer in [head.position_offsets.x_head,head.position_offsets.y_head,m.backbone.entity_encoder[0]]:
   self.assertIsNotNone(layer.weight.grad)
  self.assertGreater(float(head.position_offsets.x_head.weight.grad.abs().sum()),0)
  self.assertGreater(float(head.position_offsets.y_head.weight.grad.abs().sum()),0)
  self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
  result=head.act_batch([self.obs],greedy=True)[0];native_actions(self.obs,result[0])
  replay=head.evaluate(self.obs,result[0])[0];self.assertAlmostEqual(float(replay.detach()),result[1],places=4)
  wait=dict(resource=0,count_index=0);lp,_,entropy,_=head.evaluate(self.obs,wait);self.assertTrue(torch.isfinite(lp+entropy))
  with self.assertRaises(ValueError):head.evaluate(self.obs,dict(resource=self.ri,count_index=0,cell=0))
 def test_each_backbone_preserves_dense_positions_and_gradient(self):
  for arch,width in [('baseline',64),('multiscale',32),('entity-relations',64),('grid-attention',64),('grid-entity-cross',64),('hybrid',32),('patch-transformer',64)]:
   with self.subTest(architecture=arch):
    m=SharedSpatialPolicy(architecture=arch,map_channels=width,native_positions=True)
    action=dict(resource=self.ri,count_index=0,cell=9999,offset_x=1,offset_y=254)
    lp,_,_,_=m.combat.evaluate(self.obs,action);(-lp).backward()
    self.assertTrue(torch.isfinite(lp));self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
if __name__=='__main__':unittest.main()
