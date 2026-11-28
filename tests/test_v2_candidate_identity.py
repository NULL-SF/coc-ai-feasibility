"""Opt-in candidate identity fusion with restored complete-input V2 encoding."""
import unittest,sys,io
from pathlib import Path
from copy import deepcopy
from dataclasses import replace
from contextlib import redirect_stderr
import torch
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from training.unified_parallel_policy import UnifiedParallelPolicy
from tests.test_v3_uniform_initialization import two_choices

class V2CandidateIdentityTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self,enabled):
  argv=['--output','unused','--architecture','v3-parallel-v2','--fusion-scene-token','--v2-control-details','--v2-raw-numeric-details']
  return build_model(parse_arguments(argv+(['--candidate-identity-residual'] if enabled else [])))
 def test_common_initial_weights_and_rng_exact(self):
  torch.manual_seed(17);a=self.fresh(False);rng=torch.get_rng_state().clone();torch.manual_seed(17);b=self.fresh(True);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
  self.assertEqual(sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters()),1408)
 def test_uniform_initialization_legality_and_replay(self):
  a=self.fresh(False);b=self.fresh(True);obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():pa=a.parallel_predictions(obs);pb=b.parallel_predictions(obs)
  torch.testing.assert_close(pa['choice'],pb['choice'],atol=0,rtol=0)
  samples=[b.act_batch([o])[0] for o in obs];b.begin_training_inputs();lp,_,ent=b.evaluate_batch(obs,[x[0] for x in samples]);torch.testing.assert_close(lp.detach(),torch.tensor([x[1] for x in samples]),atol=1e-5,rtol=1e-6);(-lp-.003*ent).mean().backward();b.end_training_inputs()
 def test_manifest_roundtrip_and_old_default(self):
  for enabled in [False,True]:
   m=self.fresh(enabled);manifest=m.checkpoint_manifest();r=policy_from_manifest(manifest);r.load_state_dict(m.state_dict(),strict=True);self.assertEqual(r.checkpoint_manifest(),manifest);self.assertEqual(hasattr(r.backbone,'candidate_identity_scale'),enabled)
 def test_unsupported_adaptive_variant_rejected(self):
  m=self.fresh(True)
  with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,adaptive_candidate_fusion=True))
  with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse_arguments(['--output','unused','--architecture','v3-parallel-v2','--fusion-scene-token','--candidate-identity-residual','--adaptive-candidate-fusion'])
