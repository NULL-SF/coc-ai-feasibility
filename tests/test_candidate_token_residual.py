"""Complete field shortcut agrees with the isolated prototype without new weights."""
import importlib.util
from pathlib import Path
import unittest
import torch
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from tests.test_v3_uniform_initialization import two_choices

class CandidateTokenResidualTests(unittest.TestCase):
 def test_prototype_equivalence_rng_manifest_and_gradients(self):
  torch.set_num_threads(1)
  args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual']
  torch.manual_seed(17);old=build_model(parse_arguments(args));rng=torch.get_rng_state().clone()
  torch.manual_seed(17);new=build_model(parse_arguments(args+['--candidate-token-residual']))
  self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  for k,v in old.state_dict().items():torch.testing.assert_close(v,new.state_dict()[k],atol=0,rtol=0)
  self.assertNotIn('candidate_token_residual',old.checkpoint_manifest()['architecture'])
  self.assertTrue(new.checkpoint_manifest()['architecture']['candidate_token_residual'])
  restored=policy_from_manifest(new.checkpoint_manifest());restored.load_state_dict(new.state_dict())
  path=Path(__file__).resolve().parents[1]/'runs/v3-direct-token-residual-prototype-20261125/policy_probe.py'
  spec=importlib.util.spec_from_file_location('shortcut_probe',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  # Nonzero trained-like heads expose hidden representation and gradient differences.
  with torch.no_grad():
   for name,p in old.named_parameters():
    if name.startswith(('choice_head.','quantity_head.','position_head.')):p.add_(torch.randn_like(p)*.01)
  new.load_state_dict(old.state_dict());obs=[two_choices('draft'),two_choices('battle')]
  with module.direct_token_policy(old):a=old.parallel_predictions(obs)
  b=new.parallel_predictions(obs)
  for key in ['choice','quantity','position']:torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
  for result in [a,b]:sum(result[k][torch.isfinite(result[k])].sum() for k in ['choice','quantity','position']).backward()
  for (name,p),(other,q) in zip(old.named_parameters(),new.named_parameters()):
   self.assertEqual(name,other)
   if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=1e-6,rtol=1e-5)
