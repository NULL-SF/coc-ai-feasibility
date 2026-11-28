"""Scene-conditioned complete candidate residual; business heads unchanged."""
from dataclasses import replace
import unittest
import torch
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from training.unified_parallel_policy import UnifiedParallelPolicy
from tests.test_v3_uniform_initialization import two_choices

class AdaptiveCandidateFusionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self,enabled=True):
  args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual','--attribute-record-mlp','--v2-scene-fusion']
  return build_model(parse_arguments(args+(['--adaptive-candidate-fusion'] if enabled else [])))
 def test_same_common_initial_weights_and_exact_initial_contexts(self):
  torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh()
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
  self.assertEqual(sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters()),32896)
  obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():x=a.parallel_predictions(obs);y=b.parallel_predictions(obs)
  torch.testing.assert_close(x['contexts'],y['contexts'],atol=0,rtol=0)
  for name in ('choice_head','quantity_head','position_head'):self.assertIs(type(getattr(a,name)),type(getattr(b,name)))
 def test_gate_learns_context_and_preserves_wait_without_identity(self):
  m=self.fresh();back=m.backbone;contexts=torch.randn(3,128,requires_grad=True);objects=torch.randn(2,128,requires_grad=True)
  arrays={'identity_tokens':torch.tensor([0,1]),'fields':torch.tensor([0,1]),'identity_lengths':torch.tensor([1,0,1])}
  def tensor(name,dtype=torch.long):return arrays[name].to(dtype=dtype)
  a=back.fuse_candidate_contexts(contexts,objects,tensor)
  with torch.no_grad():back.candidate_context_gate.weight.normal_(std=.1)
  b=back.fuse_candidate_contexts(contexts,objects,tensor)
  self.assertGreater((a[0]-b[0]).abs().max().item(),1e-3)
  torch.testing.assert_close(a[1],b[1],atol=0,rtol=0)
  b[0,0].backward();self.assertGreater(back.candidate_context_gate.weight.grad.abs().max().item(),0);self.assertGreater(contexts.grad.abs().max().item(),0);self.assertGreater(objects.grad.abs().max().item(),0)
 def test_independent_uniform_heads_and_replay_masks_unchanged(self):
  m=self.fresh();obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():p=m.parallel_predictions(obs)
  torch.testing.assert_close(p['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
  q=p['quantity'].softmax(-1)
  for i,n in enumerate(p['rows']['arrays']['maximum']):
   torch.testing.assert_close(q[i,:n],torch.full((n,),1./n),atol=1e-7,rtol=1e-6);self.assertTrue((q[i,n:]==0).all())
  samples=[m.act_batch([o],greedy=True)[0] for o in obs];lp=m.evaluate_batch(obs,[x[0] for x in samples])[0]
  torch.testing.assert_close(lp.detach(),torch.tensor([x[1] for x in samples]),atol=1e-5,rtol=1e-6)
 def test_gate_off_and_on_strict_manifest_restore(self):
  for enabled in (False,True):
   m=self.fresh(enabled);manifest=m.checkpoint_manifest();self.assertEqual('adaptive_candidate_fusion' in manifest['architecture'],enabled)
   restored=policy_from_manifest(manifest);restored.load_state_dict(m.state_dict(),strict=True);self.assertEqual(restored.checkpoint_manifest(),manifest)
 def test_configuration_requires_identity_residual(self):
  m=self.fresh()
  with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,candidate_identity_residual=False))
  with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,adaptive_candidate_fusion=1))
if __name__=='__main__':unittest.main()
