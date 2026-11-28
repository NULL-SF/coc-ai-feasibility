import unittest,copy
import numpy as np
import torch
from training.curriculum import make_task
from coc_battle.spatial import SpatialObserver
from training.spatial_models import SharedSpatialPolicy
from training.semantic_state import combat_state_features,attach_semantic_backbone,FEATURE_SIZE,FEATURE_NAMES
from training.observation_transport import inference_observation
class SemanticStateTests(unittest.TestCase):
 def observation(self):
  s,p=make_task();return SpatialObserver(s,p).build(dict(step=0,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)]),dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
 def test_raw_and_numeric_payloads_match_and_static_options_do_not_dilute_features(self):
  o=self.observation();a=combat_state_features(o);np.testing.assert_array_equal(a,combat_state_features(inference_observation(o)));self.assertEqual(a.shape,(FEATURE_SIZE,))
  b=copy.deepcopy(o);unused=next(i for i in b['items'] if i.get('selected',0)==0);b['items'].extend([copy.deepcopy(unused) for _ in range(100)]);np.testing.assert_array_equal(a,combat_state_features(b))
 def test_remaining_housing_is_scaled_by_actual_capacity(self):
  o=self.observation();a=combat_state_features(o);i=next(i for i in o['items'] if i['type_id']==4000000);i['remaining']=3;b=combat_state_features(o)
  self.assertAlmostEqual(a[FEATURE_NAMES.index('undeployed_army_housing_fraction')],1.)
  self.assertAlmostEqual(b[FEATURE_NAMES.index('undeployed_army_housing_fraction')],.5)
 def test_residual_preserves_initial_policy_and_physical_parameter_sharing(self):
  torch.set_num_threads(1);torch.manual_seed(17);model=SharedSpatialPolicy();o=self.observation()
  with torch.no_grad():r,v,_,_=model.combat.distributions(o)
  attach_semantic_backbone(model);rr,vv,_,_=model.combat.distributions(o)
  torch.testing.assert_close(r.logits,rr.logits,atol=0,rtol=0);torch.testing.assert_close(v,vv,atol=0,rtol=0)
  with torch.no_grad():
   base_fused,base_maps,base_resources=model.backbone.base.forward_combat_batch([o])
   fused,maps,resources=model.backbone.forward_combat_batch([o])
   torch.testing.assert_close(fused,base_fused,atol=0,rtol=0)
   torch.testing.assert_close(maps,base_maps,atol=0,rtol=0)
   self.assertIs(resources,base_resources)
   sampled=model.combat.act_batch([o,o],greedy=True)
   self.assertEqual(sampled[0][0],sampled[1][0])
  self.assertIs(model.combat.backbone,model.draft.backbone);ids=[id(p) for p in model.parameters()];self.assertEqual(len(ids),len(set(ids)))
  (-rr.log_prob(torch.tensor(1))).backward();self.assertGreater(float(model.backbone.semantic[-1].weight.grad.abs().sum()),0)
