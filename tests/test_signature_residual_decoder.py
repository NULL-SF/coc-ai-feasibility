"""Complete candidate-query residual and existing head/manifest invariants."""
import io,unittest
from contextlib import redirect_stderr
from copy import deepcopy
import torch
from torch import nn
from training.signature_residual_decoder import SignatureResidualDecoder
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from tests.test_v3_uniform_initialization import two_choices

class SignatureResidualTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self,enabled):
  return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-v2','--fusion-scene-token','--v2-control-details','--v2-raw-numeric-details','--candidate-identity-residual']+(['--signature-query-residual'] if enabled else [])))
 def test_shared_initial_weights_rng_and_checkpoint_factory(self):
  torch.manual_seed(17);old=self.fresh(False);rng=torch.get_rng_state().clone();torch.manual_seed(17);new=self.fresh(True)
  self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  for k,v in old.state_dict().items():torch.testing.assert_close(v,new.state_dict()[k],atol=0,rtol=0)
  self.assertEqual(sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters()),128)
  self.assertNotIn('signature_query_residual',old.checkpoint_manifest()['architecture'])
  manifest=new.checkpoint_manifest();restored=policy_from_manifest(manifest);restored.load_state_dict(new.state_dict(),strict=True)
  self.assertIsInstance(restored.decoder,SignatureResidualDecoder);self.assertEqual(restored.checkpoint_manifest(),manifest)
 def test_zero_scale_recovers_existing_decoder_with_gradient_path(self):
  torch.manual_seed(17);old=nn.TransformerDecoder(nn.TransformerDecoderLayer(16,4,32,dropout=0.,batch_first=True,norm_first=True),2,nn.LayerNorm(16));new=SignatureResidualDecoder.extend(deepcopy(old))
  with torch.no_grad():new.signature_residual_scale.zero_()
  x=torch.randn(3,5,16);memory=torch.randn(3,7,16);valid=torch.arange(7)[None]<torch.tensor([7,4,2])[:,None]
  a=old(x,memory,memory_key_padding_mask=~valid);b=new(x,memory,memory_key_padding_mask=~valid)
  torch.testing.assert_close(a,b,atol=0,rtol=0);(b*torch.randn_like(b)).sum().backward();self.assertGreater(float(new.signature_residual_scale.grad.abs().max()),0)
 def test_uniform_heads_and_replay_then_real_update_gradient(self):
  old=self.fresh(False);new=self.fresh(True);new.load_state_dict(old.state_dict(),strict=False);obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():
   a=old.parallel_predictions(obs);b=new.parallel_predictions(obs)
  for name in ['choice','quantity','position']:torch.testing.assert_close(a[name],b[name],atol=0,rtol=0)
  samples=[new.act_batch([o])[0] for o in obs];new.begin_training_inputs();lp,_,entropy=new.evaluate_batch(obs,[s[0] for s in samples]);torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6);(-lp-.003*entropy).mean().backward();new.end_training_inputs()
  torch.optim.SGD(new.parameters(),lr=.01).step();new.zero_grad(set_to_none=True);new.begin_training_inputs();lp,_,entropy=new.evaluate_batch(obs,[s[0] for s in samples]);(-lp-.003*entropy).mean().backward();new.end_training_inputs()
  self.assertGreater(float(new.decoder.signature_residual_scale.grad.abs().max()),0)
 def test_incompatible_flags_rejected(self):
  base=['--output','unused','--signature-query-residual']
  for more in [[],['--architecture','v3-parallel-v2','--fusion-scene-token'],['--architecture','v3-parallel-v2','--fusion-scene-token','--candidate-identity-residual','--independent-candidate-queries']]:
   with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse_arguments(base+more)
