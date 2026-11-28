"""Independent query semantics, padding gradients and saved-policy compatibility."""
from copy import deepcopy
import unittest,io
from contextlib import redirect_stderr
import torch
from torch import nn
from training.independent_candidate_decoder import IndependentCandidateDecoder
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from tests.test_v3_uniform_initialization import two_choices

class IndependentCandidateTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self,enabled):
  return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-v2','--fusion-scene-token','--v2-control-details','--v2-raw-numeric-details','--candidate-identity-residual']+(['--independent-candidate-queries'] if enabled else [])))
 def test_initial_weights_rng_and_manifest_roundtrip(self):
  torch.manual_seed(17);a=self.fresh(False);rng=torch.get_rng_state().clone();torch.manual_seed(17);b=self.fresh(True)
  self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
  self.assertNotIn('independent_candidate_queries',a.checkpoint_manifest()['architecture'])
  manifest=b.checkpoint_manifest();c=policy_from_manifest(manifest);c.load_state_dict(b.state_dict(),strict=True)
  self.assertIsInstance(c.decoder,IndependentCandidateDecoder);self.assertEqual(c.checkpoint_manifest(),manifest)
 def test_diagonal_reference_padding_outputs_and_all_gradients(self):
  torch.manual_seed(17)
  a=nn.TransformerDecoder(nn.TransformerDecoderLayer(16,4,32,dropout=0.,batch_first=True,norm_first=True),2,nn.LayerNorm(16));b=deepcopy(a);b.__class__=IndependentCandidateDecoder
  valid=torch.arange(5)[None]<torch.tensor([5,3,1])[:,None]
  mv=torch.arange(7)[None]<torch.tensor([7,4,2])[:,None]
  mask=(~torch.eye(5,dtype=torch.bool)).expand(3,5,5).clone();mask[:,:,0]&=valid;mask=mask.repeat_interleave(4,dim=0)
  x=torch.randn(3,5,16);memory=torch.randn(3,7,16);target=torch.randn_like(x);results=[]
  for decoder in [a,b]:
   inputs=x.clone().requires_grad_();scene=memory.clone().requires_grad_()
   y=decoder(inputs,scene,memory_key_padding_mask=~mv,tgt_key_padding_mask=~valid,**({'tgt_mask':mask} if decoder is a else {}));(y[valid]*target[valid]).sum().backward()
   results.append((y[valid].detach(),inputs.grad,scene.grad,{k:p.grad for k,p in decoder.named_parameters()}))
  for av,bv in zip(results[0][:3],results[1][:3]):torch.testing.assert_close(av,bv,atol=3e-6,rtol=2e-5)
  for k,v in results[0][3].items():torch.testing.assert_close(v,results[1][3][k],atol=1e-5,rtol=2e-5)
  with torch.no_grad():
   original=b(x,memory);changed=x.clone();changed[:,0]+=10;altered=b(changed,memory)
   torch.testing.assert_close(original[:,1:],altered[:,1:],atol=0,rtol=0)
 def test_uniform_heads_legality_and_batched_replay(self):
  m=self.fresh(True);obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():p=m.parallel_predictions(obs)
  torch.testing.assert_close(p['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
  samples=[m.act_batch([o])[0] for o in obs];m.begin_training_inputs();lp,_,ent=m.evaluate_batch(obs,[s[0] for s in samples]);torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6);(-lp-.003*ent).mean().backward();m.end_training_inputs()
  # Uniform terminal weights initially block upstream gradients. A real first
  # update opens the path; verify the next backward reaches scene attention.
  torch.optim.SGD(m.parameters(),lr=.01).step();m.zero_grad(set_to_none=True)
  m.begin_training_inputs();lp,_,ent=m.evaluate_batch(obs,[s[0] for s in samples]);(-lp-.003*ent).mean().backward();m.end_training_inputs()
  self.assertGreater(float(m.decoder.layers[0].multihead_attn.in_proj_weight.grad.abs().max()),0)
 def test_cli_rejects_other_architectures(self):
  with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse_arguments(['--output','unused','--architecture','legacy','--independent-candidate-queries'])
 def test_complete_object_initialization_manifest_and_protocol(self):
  args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual']
  torch.manual_seed(17);a=build_model(parse_arguments(args));rng=torch.get_rng_state().clone()
  torch.manual_seed(17);b=build_model(parse_arguments(args+['--independent-candidate-queries']))
  self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
  manifest=b.checkpoint_manifest();restored=policy_from_manifest(manifest);restored.load_state_dict(b.state_dict(),strict=True)
  self.assertIsInstance(restored.decoder,IndependentCandidateDecoder)
  self.assertEqual(manifest,restored.checkpoint_manifest())
  for key in ('protocol','probability_contract','head_initialization','wait_quantity_encoding'):
   self.assertEqual(a.checkpoint_manifest().get(key),manifest.get(key))
  obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():
   x=a.parallel_predictions(obs);y=b.parallel_predictions(obs)
  for key in ('choice','quantity','position'):torch.testing.assert_close(x[key],y[key],atol=0,rtol=0)
  with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parse_arguments(['--output','unused','--architecture','v3-parallel-object','--independent-candidate-queries'])
