"""Half-tile action semantics, independent of the 50x50 observation grid."""
from copy import deepcopy
import unittest
import numpy as np
import torch
from coc_battle.spatial import SpatialObserver,native_actions
from training.curriculum import make_task
from training.spatial_models import SpatialActorCritic

class HalfTileTests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1)
  s,p=make_task();s['policy_position_subdivisions']=2
  self.observer=SpatialObserver(s,p)
  self.frame=dict(step=8,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)])
  self.native=dict(observation_step=8,entities=[],deployment_mask=[0]*2500,deployment_mask_half=[1]*10000)
 def test_mapping_and_exact_mask(self):
  self.native['deployment_mask_half'][1]=0
  o=self.observer.build(self.frame,self.native)
  self.assertEqual(o['grid'].shape[-2:],(50,50));self.assertEqual(o['position_grid_size'],[100,100])
  ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='troop')
  for cell,expected in [(0,(.25,.25)),(9999,(49.75,49.75)),(100,(.25,.75))]:
   a=native_actions(o,dict(resource=ri,cell=cell,count_index=0))[0]
   self.assertEqual((a['x'],a['y']),expected)
  with self.assertRaises(ValueError):native_actions(o,dict(resource=ri,cell=1,count_index=0))
  self.assertTrue(o['grid'][2,0,0]);self.assertFalse(o['resources'][ri]['position_mask'][0,1])
 def test_scalar_batch_replay_and_gradient(self):
  o=self.observer.build(self.frame,self.native);m=SpatialActorCritic(recurrent=True)
  ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='troop')
  resource,value,h,aux=m.distributions(o,None);cell,count=m.conditional(o,ri,aux)
  self.assertEqual(cell.logits.numel(),10000)
  action=dict(resource=ri,cell=9999,count_index=0)
  scalar,_,_,_=m.evaluate(o,action)
  fused,maps=m.backbone.forward_batch([o]);batch=m.evaluate_encoded_batch([o],[action],m.memory(fused,torch.zeros_like(fused)),maps)[0]
  self.assertTrue(torch.allclose(scalar,batch[0],atol=2e-5))
  (-batch.sum()).backward()
  self.assertGreater(float(m.cell_query.weight.grad.abs().sum()),0.)
  self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
  result=m.act_batch([o],greedy=True)[0];self.assertTrue(np.isfinite(result[1]));native_actions(o,result[0])
if __name__=='__main__':unittest.main()
