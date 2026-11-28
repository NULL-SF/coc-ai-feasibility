"""Shared-prefix fusion preserves heads, initialization and legal replay."""
from copy import deepcopy
from dataclasses import replace
from contextlib import redirect_stderr
import io,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from coc_battle.unified_actions import token
from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr
from training.candidate_prefix_fusion import build_layout,dense_mask
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from training.unified_v3_policy import UnifiedV3Policy
from training.unified_learner import UnifiedGRPOLearner
from tests.test_v3_uniform_initialization import two_choices

class PrefixFusionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self,enabled):
  return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-v2','--fusion-scene-token','--v2-control-details','--v2-raw-numeric-details','--candidate-identity-residual']+(['--candidate-prefix-tree'] if enabled else [])))
 def test_parameters_rng_and_manifest_compatibility(self):
  torch.manual_seed(17);old=self.fresh(False);rng=torch.get_rng_state().clone();torch.manual_seed(17);new=self.fresh(True)
  self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertEqual(set(old.state_dict()),set(new.state_dict()))
  for key,value in old.state_dict().items():torch.testing.assert_close(value,new.state_dict()[key],atol=0,rtol=0)
  self.assertNotIn('candidate_prefix_tree',old.checkpoint_manifest()['architecture'])
  manifest=new.checkpoint_manifest();restored=policy_from_manifest(manifest);restored.load_state_dict(new.state_dict(),strict=True);self.assertEqual(restored.checkpoint_manifest(),manifest)
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'model.pt';UnifiedGRPOLearner(new,devices=['cpu']).save(path)
   with self.assertRaisesRegex(ValueError,'Incompatible unified checkpoint'):UnifiedGRPOLearner(old,devices=['cpu']).load(path)
 def test_layout_sharing_content_and_padding(self):
  def leaf(resource):return {'choices':[token('operation','deploy_troop'),token('source','army'),token('resource',resource,node(resource,'resource'))]}
  obs=[{'legal_actions':[leaf(4000000),leaf(4000001)]},{'legal_actions':[leaf(4000000)]}]
  layout=build_layout(obs);self.assertEqual(layout['sizes'],[4,3]);mask=dense_mask(layout)
  self.assertTrue(mask[0,2,3]);self.assertTrue(mask[0,3,2]);self.assertFalse(mask.all(-1).any());self.assertTrue(mask[1,:3,3].all())
  different=[{'legal_actions':[{'choices':[token('operation','set_equipment'),token('hero',28000000,node(28000000,'resource',attributes=[attr('hp',hp)])),token('equipment',gear)]} for hp,gear in [(100,90000000),(200,90000001)]]}]
  self.assertEqual(build_layout(different)['node_count'],5)
 def test_uniform_heads_single_encoder_and_replay_gradients(self):
  from unittest.mock import patch
  old=self.fresh(False);new=self.fresh(True);new.load_state_dict(old.state_dict());obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():
   a=old.parallel_predictions(obs)
   with patch.object(new.backbone.typed_encoder,'forward',wraps=new.backbone.typed_encoder.forward) as encode:b=new.parallel_predictions(obs)
   self.assertEqual(encode.call_count,1)
  for name in ['choice','quantity','position']:torch.testing.assert_close(a[name],b[name],atol=0,rtol=0)
  samples=[new.act_batch([o])[0] for o in obs];new.begin_training_inputs();lp,_,entropy=new.evaluate_batch(obs,[s[0] for s in samples]);torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6);(-lp-.003*entropy).mean().backward();new.end_training_inputs()
  torch.optim.SGD(new.parameters(),lr=.01).step();new.zero_grad(set_to_none=True);new.begin_training_inputs();lp,_,entropy=new.evaluate_batch(obs,[s[0] for s in samples]);(-lp-.003*entropy).mean().backward();new.end_training_inputs()
  self.assertGreater(float(new.row_projection[0].weight.grad.abs().max()),0);self.assertTrue(all(torch.isfinite(p.grad).all() for p in new.parameters() if p.grad is not None))
 def test_invalid_configuration_and_cli_rejected(self):
  base=['--output','unused','--candidate-prefix-tree']
  for more in [[],['--architecture','v3-parallel-v2','--fusion-scene-token'],['--architecture','v3-parallel-v2','--fusion-scene-token','--candidate-identity-residual','--signature-query-residual']]:
   with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse_arguments(base+more)
  model=self.fresh(True)
  with self.assertRaises(ValueError):UnifiedV3Policy(model.config)
  with self.assertRaises(ValueError):type(model)(replace(model.config,candidate_prefix_tree=1))
 def test_object_frontend_keeps_parameters_and_parallel_head_contract(self):
  args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual']
  torch.manual_seed(17);old=build_model(parse_arguments(args));rng=torch.get_rng_state().clone()
  torch.manual_seed(17);new=build_model(parse_arguments(args+['--candidate-prefix-tree']))
  self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  self.assertEqual(sum(p.numel() for p in new.parameters()),2870283)
  for key,value in old.state_dict().items():torch.testing.assert_close(value,new.state_dict()[key],atol=0,rtol=0)
  restored=policy_from_manifest(new.checkpoint_manifest());restored.load_state_dict(new.state_dict(),strict=True)
  obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():
   a=old.parallel_predictions(obs);b=new.parallel_predictions(obs)
   for field in ['choice','quantity','position']:torch.testing.assert_close(a[field],b[field],atol=0,rtol=0)
  samples=[new.act_batch([o])[0] for o in obs]
  for step in range(2):
   new.zero_grad(set_to_none=True);new.begin_training_inputs();lp,_,entropy=new.evaluate_batch(obs,[s[0] for s in samples]);(-lp-.003*entropy).mean().backward();new.end_training_inputs()
   self.assertTrue(all(torch.isfinite(p.grad).all() for p in new.parameters() if p.grad is not None))
   if step==0:torch.optim.SGD(new.parameters(),lr=.01).step()
  self.assertGreater(float(new.row_projection[0].weight.grad.abs().max()),0)
