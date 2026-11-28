"""Full shared V3 input with an opt-in direct V2-style scene fusion."""
from copy import deepcopy
from dataclasses import replace
import unittest
import pickle
import torch
from coc_battle.entity_schema import attr
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from training.unified_parallel_policy import UnifiedParallelPolicy
from training.v3_set_encoder import typed_json
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices

class V2SceneFusionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self,enabled=True):
  args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual','--attribute-record-mlp']
  return build_model(parse_arguments(args+(['--v2-scene-fusion'] if enabled else [])))
 def test_same_seed_common_parameters_and_unchanged_heads(self):
  torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh()
  for k,v in b.state_dict().items():torch.testing.assert_close(v,a.state_dict()[k],atol=0,rtol=0)
  self.assertEqual(sum(p.numel() for p in a.parameters())-sum(p.numel() for p in b.parameters()),17664)
  self.assertIsNone(b.backbone.encoder.norm);self.assertIsNone(b.backbone.xy);self.assertIsNone(b.backbone.source)
  self.assertEqual(len(b.backbone.encoder.layers),3)
  for name in ('choice_head','quantity_head','position_head'):self.assertIs(type(getattr(a,name)),type(getattr(b,name)))
 def test_manifest_strict_restore_default_and_candidate(self):
  for enabled in (False,True):
   m=self.fresh(enabled);manifest=m.checkpoint_manifest();self.assertEqual('v2_scene_fusion' in manifest['architecture'],enabled)
   restored=policy_from_manifest(manifest);restored.load_state_dict(m.state_dict(),strict=True);self.assertEqual(restored.checkpoint_manifest(),manifest)
  m=self.fresh()
  with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,v2_scene_fusion='yes'))
  with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,fusion_scene_token=False))
 def test_complete_shared_frontend_unchanged_before_fusion(self):
  torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh();o=fixture();roots=o['typed_entities']['entities']+o['typed_entities']['resources']+[o['typed_entities']['context']]
  with torch.no_grad():x=a.backbone.shared_encoder.encode_typed(roots);y=b.backbone.shared_encoder.encode_typed(roots)
  torch.testing.assert_close(x,y,atol=0,rtol=0)
  packed=[m.backbone.shared_encoder.pack(typed_json(roots,owner=m.backbone.shared_encoder)) for m in (a,b)]
  self.assertEqual(pickle.dumps(packed[0],protocol=5),pickle.dumps(packed[1],protocol=5))
 def test_coordinates_retained_without_duplicate_projection(self):
  m=self.fresh();a=fixture();b=deepcopy(a);b['typed_entities']['entities'][0]['attributes'][0]=attr('x',.8,normalized=True)
  x=m.memory_batch([a])[0];y=m.memory_batch([b])[0]
  self.assertGreater((x-y).abs().max().item(),1e-4)
  m.zero_grad(set_to_none=True);y[...,0].sum().backward();self.assertGreater(m.backbone.shared_encoder.basic_network[0].weight.grad.abs().max().item(),0)
 def test_uniform_heads_masks_and_batched_replay(self):
  m=self.fresh();obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():pred=m.parallel_predictions(obs)
  torch.testing.assert_close(pred['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
  q=pred['quantity'].softmax(-1)
  for i,n in enumerate(pred['rows']['arrays']['maximum']):
   torch.testing.assert_close(q[i,:n],torch.full((n,),1./n),atol=1e-7,rtol=1e-6);self.assertTrue((q[i,n:]==0).all())
  samples=[m.act_batch([o],greedy=True)[0] for o in obs];lp=m.evaluate_batch(obs,[s[0] for s in samples])[0]
  torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6)
if __name__=='__main__':unittest.main()
