"""Fusion affine initialization changes no heads, supports or model size."""
from dataclasses import replace
from contextlib import redirect_stderr
import io,tempfile,unittest
from pathlib import Path
import torch
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from training.unified_learner import UnifiedGRPOLearner
from tests.test_v3_uniform_initialization import two_choices

class FusionNormInitializationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def model(self,gain=1.):
  return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual','--candidate-fusion-norm-gain',str(gain)]))
 def test_one_existing_tensor_changes_rng_and_heads_preserved(self):
  torch.manual_seed(17);old=self.model();rng=torch.get_rng_state().clone();torch.manual_seed(17);new=self.model(4)
  self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  self.assertEqual(sum(p.numel() for p in new.parameters()),2870283)
  changed=[k for k in old.state_dict() if not torch.equal(old.state_dict()[k],new.state_dict()[k])]
  self.assertEqual(changed,['backbone.candidate_fusion_norm.weight'])
  for name in ['choice_head','quantity_head','position_head']:
   for k,v in getattr(old,name).state_dict().items():torch.testing.assert_close(v,getattr(new,name).state_dict()[k],atol=0,rtol=0)
  obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():
   a=old.parallel_predictions(obs);b=new.parallel_predictions(obs)
   for name in ['choice','quantity','position']:torch.testing.assert_close(a[name],b[name],atol=0,rtol=0)
 def test_manifest_and_learned_gain_roundtrip(self):
  old=self.model();new=self.model(4)
  self.assertNotIn('candidate_fusion_norm_gain',old.checkpoint_manifest()['architecture'])
  self.assertEqual(new.checkpoint_manifest()['architecture']['candidate_fusion_norm_gain'],4.)
  with torch.no_grad():new.backbone.candidate_fusion_norm.weight.fill_(3.75)
  restored=policy_from_manifest(new.checkpoint_manifest());restored.load_state_dict(new.state_dict(),strict=True)
  torch.testing.assert_close(restored.backbone.candidate_fusion_norm.weight,torch.full((128,),3.75),atol=0,rtol=0)
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'model.pt';UnifiedGRPOLearner(new,devices=['cpu']).save(path)
   with self.assertRaisesRegex(ValueError,'Incompatible unified checkpoint'):UnifiedGRPOLearner(old,devices=['cpu']).load(path)
 def test_replay_and_upstream_gradients_after_head_update(self):
  model=self.model(4);obs=[two_choices('draft'),two_choices('battle')];samples=[model.act_batch([o])[0] for o in obs]
  for step in range(2):
   model.zero_grad(set_to_none=True);model.begin_training_inputs();lp,_,entropy=model.evaluate_batch(obs,[s[0] for s in samples])
   if step==0:torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6)
   (-lp-.003*entropy).mean().backward();model.end_training_inputs()
   self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
   if step==0:torch.optim.SGD(model.parameters(),lr=.01).step()
  self.assertGreater(float(model.row_projection[0].weight.grad.abs().max()),0)
 def test_invalid_gains_and_variant_combinations_rejected(self):
  base=['--output','unused','--architecture','v3-parallel-object','--candidate-identity-residual']
  for value in ['0','-1','nan','inf']:
   with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse_arguments(base+['--candidate-fusion-norm-gain',value])
  with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse_arguments(base+['--candidate-fusion-norm-gain','4','--candidate-prefix-tree'])
  model=self.model()
  for gain in [True,0,-1,float('nan'),float('inf')]:
   with self.assertRaises(ValueError):type(model)(replace(model.config,candidate_fusion_norm_gain=gain))
