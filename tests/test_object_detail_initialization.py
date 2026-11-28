"""Object detail initialization preserves inputs, heads and learned checkpoint gains."""
from contextlib import redirect_stderr
from dataclasses import replace
import io
import unittest
import torch
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from tests.test_v3_uniform_initialization import two_choices

class ObjectDetailInitializationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def model(self,scale=.1):
  return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual','--object-detail-initial-scale',str(scale)]))
 def test_only_existing_gain_changes_rng_protocol_and_uniform_heads_preserved(self):
  torch.manual_seed(17);old=self.model();rng=torch.get_rng_state().clone()
  torch.manual_seed(17);new=self.model(.01)
  self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  self.assertEqual(sum(p.numel() for p in old.parameters()),sum(p.numel() for p in new.parameters()))
  changed=[k for k,v in old.state_dict().items() if not torch.equal(v,new.state_dict()[k])]
  self.assertEqual(changed,['backbone.shared_encoder.detail_scale'])
  self.assertTrue(new.backbone.shared_encoder.detail_scale.requires_grad)
  for key in ('protocol','head_initialization','probability_contract','wait_quantity_encoding'):
   self.assertEqual(old.checkpoint_manifest().get(key),new.checkpoint_manifest().get(key))
  obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():a=old.parallel_predictions(obs);b=new.parallel_predictions(obs)
  for key in ('choice','quantity','position'):torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
 def test_default_manifest_and_learned_gain_roundtrip(self):
  self.assertNotIn('object_detail_initial_scale',self.model().checkpoint_manifest()['architecture'])
  model=self.model(.01);manifest=model.checkpoint_manifest()
  self.assertEqual(manifest['architecture']['object_detail_initial_scale'],.01)
  with torch.no_grad():model.backbone.shared_encoder.detail_scale.fill_(.027)
  restored=policy_from_manifest(manifest);restored.load_state_dict(model.state_dict(),strict=True)
  self.assertEqual(restored.checkpoint_manifest(),manifest)
  torch.testing.assert_close(restored.backbone.shared_encoder.detail_scale,torch.full((128,),.027),atol=0,rtol=0)
 def test_invalid_initializations_rejected(self):
  args=['--output','unused','--architecture','v3-parallel-object']
  for value in ('0','-1','nan','inf'):
   with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse_arguments(args+['--object-detail-initial-scale',value])
  with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse_arguments(['--output','unused','--architecture','v3-parallel-v2','--object-detail-initial-scale','.01'])
  model=self.model()
  for value in (True,0,-1,float('nan'),float('inf')):
   with self.assertRaises(ValueError):type(model)(replace(model.config,object_detail_initial_scale=value))
