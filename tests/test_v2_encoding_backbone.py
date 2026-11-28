"""Pure V2 encoding/fusion behind unchanged current parallel business heads."""
from copy import deepcopy
from dataclasses import replace
import unittest
import torch
from training.unified_run import build_model,parse_arguments
from training.unified_policy import UnifiedBackbone,UnifiedPolicyConfig,policy_from_manifest
from training.unified_parallel_policy import UnifiedParallelPolicy
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices

class V2EncodingBackboneTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self):return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-v2','--fusion-scene-token']))
 def test_original_backbone_initialization_is_reused(self):
  torch.manual_seed(17);old=UnifiedBackbone(UnifiedPolicyConfig())
  torch.manual_seed(17);new=self.fresh().backbone
  for k,v in old.state_dict().items():torch.testing.assert_close(v,new.state_dict()[k],atol=0,rtol=0)
  self.assertIsNone(new.encoder.norm);self.assertEqual(len(new.encoder.layers),3);self.assertEqual(new.control[0].out_features,256)
  self.assertEqual(float(new.scene.detach().abs().max()),0);self.assertFalse(hasattr(new,'xy'));self.assertFalse(hasattr(new,'source'))
 def test_scene_and_candidate_vectors_match_original(self):
  m=self.fresh();old=UnifiedBackbone(UnifiedPolicyConfig());old.load_state_dict(m.backbone.state_dict(),strict=True)
  a=fixture();b=deepcopy(a);b['typed_entities']['entities']=b['typed_entities']['entities'][:1];obs=[a,b];nodes=[a['typed_entities']['resources'][0]]
  with torch.no_grad():memory,valid,candidates=m.backbone.forward_with_candidates(obs,nodes)
  for i,o in enumerate(obs):
   with torch.no_grad():expected=old(o)[0]
   torch.testing.assert_close(memory[i,:len(expected)],expected,atol=3e-6,rtol=1e-5);self.assertEqual(int(valid[i].sum()),len(expected))
  with torch.no_grad():expected=old.typed_encoder(nodes)
  torch.testing.assert_close(candidates,expected,atol=3e-6,rtol=1e-5)
 def test_field_status_and_nested_children_reach_encoder(self):
  from tests.test_v3_relation_object_pooling import RelationObjectPoolingTests
  # The fixture contains a future arbitrary JSON attribute; omit it only in
  # this old-format unit fixture, not in observation preparation or production.
  a=RelationObjectPoolingTests().nested();a['attributes']=a['attributes'][:-1];b=deepcopy(a);b['configuration']=b['configuration'][:1];c=deepcopy(a);c['attributes'][2]['status']='unknown'
  enc=self.fresh().backbone.typed_encoder;x=enc([a,b,c]);self.assertTrue(torch.isfinite(x).all());self.assertGreater(float((x[0]-x[1]).detach().abs().max()),1e-5);self.assertGreater(float((x[0]-x[2]).detach().abs().max()),1e-5)
  x[:,0].sum().backward();self.assertGreater(float(enc.fusion[0].weight.grad.abs().max()),0);self.assertGreater(float(enc.attribute[0].weight.grad.abs().max()),0)
 def test_current_heads_uniform_legality_and_replay(self):
  m=self.fresh();observations=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():p=m.parallel_predictions(observations)
  torch.testing.assert_close(p['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
  q=p['quantity'].softmax(-1)
  for i,n in enumerate(p['rows']['arrays']['maximum']):torch.testing.assert_close(q[i,:n],torch.full((n,),1/n),atol=1e-7,rtol=1e-6);self.assertTrue((q[i,n:]==0).all())
  samples=[m.act_batch([o])[0] for o in observations];m.begin_training_inputs();lp,_,entropy=m.evaluate_batch(observations,[s[0] for s in samples]);torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6);(-lp-.003*entropy).mean().backward();m.end_training_inputs()
 def test_current_head_classes_and_wait_encoding(self):
  m=self.fresh();control=build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual']))
  for name in ['choice_head','quantity_head','position_head']:self.assertIs(type(getattr(m,name)),type(getattr(control,name)))
  self.assertEqual(m.wait_quantity_encoding,control.wait_quantity_encoding);self.assertEqual(m.head_initialization,control.head_initialization);self.assertEqual(m.probability_contract,control.probability_contract);self.assertEqual(len(m.decoder.layers),2)
 def test_all19_new_registered_fields_are_encoded(self):
  import json
  from pathlib import Path
  from coc_battle.entity_schema import KEYS,attr
  from coc_battle.entity_observation import node
  old=json.loads(Path('runs/v3-learning-goal-20261124/v2-frozen-runtime/coc_battle/entity_registry_v1.json').read_text())
  added=sorted(set(KEYS)-set(old['keys']));self.assertEqual(len(added),19)
  nodes=[node(attributes=[attr(k,1.)]) for k in added]+[node()]
  enc=self.fresh().backbone.typed_encoder;x=enc(nodes)
  for row in x[:-1]:self.assertGreater(float((row-x[-1]).detach().abs().max()),1e-5)
  x[:-1,0].sum().backward()
  for k in added:self.assertGreater(float(enc.keys.weight.grad[KEYS[k]].abs().max()),0)
 def test_manifest_restore_and_configuration(self):
  m=self.fresh();manifest=m.checkpoint_manifest();restored=policy_from_manifest(manifest);restored.load_state_dict(m.state_dict(),strict=True);self.assertEqual(restored.checkpoint_manifest(),manifest)
  self.assertIn('diagnostic typed baseline',manifest['input_coverage']);self.assertFalse(m.config.candidate_identity_residual)
  with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,pre_fusion_interaction=True))
  with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,encoder_layers=2))
  self.assertTrue(UnifiedParallelPolicy(replace(m.config,candidate_identity_residual=True)).config.candidate_identity_residual)
