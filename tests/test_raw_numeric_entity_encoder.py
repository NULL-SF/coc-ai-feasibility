"""Raw information and gradient-preserving cache integration with V2 recursion."""
import unittest
from copy import deepcopy
import torch
from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr,type_vocabulary
from training.typed_entity_encoder import TypedEntityEncoder
from training.raw_numeric_entity_encoder import RawNumericEncoder
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest

class RawNumericTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def encoder(self):return TypedEntityEncoder(max(type_vocabulary().values())+1,128)
 def test_original_initialization_and_rng_retained(self):
  torch.manual_seed(17);old=self.encoder();new=deepcopy(old);rng=torch.get_rng_state().clone();RawNumericEncoder.extend(new);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  roots=[node(28000001,'unit',attributes=[attr('hp',100.)])]
  torch.testing.assert_close(old(roots),new(roots),atol=2e-6,rtol=1e-5)
  self.assertEqual(sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters()),96)
 def test_scalar_vector_and_nested_raw_values_are_available(self):
  e=RawNumericEncoder.extend(self.encoder());a=node(28000001,'unit',attributes=[attr('hp',100.),attr('Damage',[1.,2.,3.])]);b=deepcopy(a);b['attributes'][0]['raw_value']=150.;c=deepcopy(a);c['attributes'][1]['raw_value']=[3.,2.,1.]
  with torch.no_grad():e.numbers[0].weight[:,1:].normal_(std=.02)
  roots=[node(26000053,'resource',children=[x]) for x in [a,b,c]];y=e(roots)
  self.assertGreater(float((y[0]-y[1]).detach().abs().max()),1e-6);self.assertGreater(float((y[0]-y[2]).detach().abs().max()),1e-6)
  y[:,0].sum().backward();self.assertGreater(float(e.numbers[0].weight.grad[:,1:].abs().max()),0)
 def test_batch_cache_preserves_outputs_and_gradients(self):
  e=RawNumericEncoder.extend(self.encoder());roots=[node(28000001,'unit',attributes=[attr('hp',100.)])];e.begin_training_inputs();results=[]
  for _ in range(2):
   e.zero_grad(set_to_none=True);y=e(roots);y[:,0].sum().backward();results.append((y.detach().clone(),{k:p.grad.clone() for k,p in e.named_parameters() if p.grad is not None}))
  torch.testing.assert_close(results[0][0],results[1][0],atol=0,rtol=0)
  for k,v in results[0][1].items():torch.testing.assert_close(v,results[1][1][k],atol=0,rtol=0)
  stats=e.end_training_inputs();self.assertEqual(stats['hits'],1);self.assertIsNone(e._training_inputs)
 def test_known_null_is_distinct_from_zero_and_unknown(self):
  e=RawNumericEncoder.extend(self.encoder())
  roots=[node(attributes=[attr('hp_fraction',None,status='known')]),node(attributes=[attr('hp_fraction',0.,normalized=True)]),node(attributes=[attr('hp_fraction',None)])]
  prepared=e._adapt(roots)
  self.assertEqual(prepared[0].arrays[0][0,2],0)
  self.assertEqual(prepared[2].arrays[0][0,2],1)
  self.assertEqual(prepared[0].arrays[1][0,3],0)
  self.assertEqual(prepared[1].arrays[1][0,3],1)
  with torch.no_grad():e.numbers[0].weight[:,1:].normal_(std=.02)
  y=e(roots)
  self.assertGreater(float((y[0]-y[1]).detach().abs().max()),1e-6)
  self.assertGreater(float((y[0]-y[2]).detach().abs().max()),1e-6)
 def test_manifest_roundtrip_and_opt_in(self):
  for enabled in [False,True]:
   argv=['--output','unused','--architecture','v3-parallel-v2','--fusion-scene-token','--v2-control-details']+(['--v2-raw-numeric-details'] if enabled else [])
   m=build_model(parse_arguments(argv));manifest=m.checkpoint_manifest();r=policy_from_manifest(manifest);r.load_state_dict(m.state_dict(),strict=True);self.assertEqual(r.checkpoint_manifest(),manifest);self.assertEqual('v2_raw_numeric_details' in manifest['architecture'],enabled)
   self.assertEqual(r.backbone.typed_encoder.numbers[0].in_features,4 if enabled else 1)
