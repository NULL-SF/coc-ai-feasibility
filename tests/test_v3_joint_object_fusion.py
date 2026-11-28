"""Joint object residual preserves initial behavior and learns shared features."""
from copy import deepcopy
from dataclasses import replace
import unittest
import torch
from coc_battle.entity_schema import attr
from coc_battle.entity_observation import node
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from training.unified_parallel_policy import UnifiedParallelPolicy
from tests.test_v3_uniform_initialization import two_choices

class JointObjectFusionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self,enabled=True):
  args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual']
  return build_model(parse_arguments(args+(['--joint-object-fusion'] if enabled else [])))
 def nested(self):
  hero=node(28000000,'unit',attributes=[attr('hp',100),attr('x',None,status='unknown')])
  return node(26000017,'resource',attributes=[attr('hp',300),attr('y',None,status='not_applicable')],children=[hero,hero])
 def test_exact_common_initial_weights_and_complete_hidden_features(self):
  torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh()
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
  self.assertEqual(sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters()),49408)
  roots=[self.nested(),node(4000000,'unit',attributes=[attr('hp',50)])]
  torch.testing.assert_close(a.backbone.shared_encoder.encode_typed(roots),b.backbone.shared_encoder.encode_typed(roots),atol=0,rtol=0)
 def test_zero_residual_starts_exact_and_all_layers_can_learn(self):
  enc=self.fresh().backbone.shared_encoder;self.assertEqual(float(enc.joint_fusion[-1].weight.detach().abs().max()),0)
  opt=torch.optim.SGD(enc.parameters(),lr=.01)
  for _ in range(2):
   opt.zero_grad();x=enc.encode_typed([self.nested()]);x[:,0].sum().backward();opt.step()
  for p in (enc.joint_fusion[0].weight,enc.joint_fusion[-1].weight,enc.basic_network[0].weight,enc.aggregate[0].weight):
   self.assertIsNotNone(p.grad);self.assertGreater(float(p.grad.abs().max()),0)
 def test_generic_and_anchorless_inputs_stay_exact(self):
  torch.manual_seed(17);a=self.fresh(False).backbone.shared_encoder;torch.manual_seed(17);b=self.fresh().backbone.shared_encoder
  roots=[{'foo':['未知',True,{'v':[1,2]}]},[],{},None]
  torch.testing.assert_close(a(roots),b(roots),atol=0,rtol=0)
  with torch.no_grad():b.joint_fusion[-1].weight.fill_(.1)
  anchorless=node(0,'configuration',attributes=[attr('ability_ready',True)])
  torch.testing.assert_close(a.encode_typed([anchorless]),b.encode_typed([anchorless]),atol=0,rtol=0)
 def test_nested_permutation_multiplicity_and_full_statuses(self):
  enc=self.fresh().backbone.shared_encoder;a=self.nested();b=deepcopy(a);b['attributes'].reverse();b['configuration'].reverse();c=deepcopy(a);c['configuration']=c['configuration'][:1];d=deepcopy(a);d['attributes'][1]=attr('y',None,status='unknown')
  x=enc.encode_typed([a,b,c,d]);torch.testing.assert_close(x[0],x[1],atol=3e-6,rtol=1e-5)
  for i in (2,3):self.assertGreater(float((x[0]-x[i]).abs().max().detach()),1e-5)
 def test_all_head_inputs_initially_match_control(self):
  torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh();obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():x=a.parallel_predictions(obs);y=b.parallel_predictions(obs)
  for key in ('contexts','choice','quantity','position'):
   if isinstance(x[key],torch.Tensor):torch.testing.assert_close(x[key],y[key],atol=0,rtol=0)
 def test_uniform_legal_distributions_and_replay(self):
  m=self.fresh();obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():p=m.parallel_predictions(obs)
  torch.testing.assert_close(p['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
  for i,n in enumerate(p['rows']['arrays']['maximum']):
   q=p['quantity'][i].softmax(-1);torch.testing.assert_close(q[:n],torch.full((n,),1/n),atol=1e-7,rtol=1e-6);self.assertTrue((q[n:]==0).all())
  samples=[m.act_batch([o])[0] for o in obs];lp=m.evaluate_batch(obs,[s[0] for s in samples])[0];torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6)
 def test_strict_manifest_restore_and_invalid_combinations(self):
  for enabled in (False,True):
   m=self.fresh(enabled);manifest=m.checkpoint_manifest();self.assertEqual('joint_object_fusion' in manifest['architecture'],enabled);n=policy_from_manifest(manifest);n.load_state_dict(m.state_dict(),strict=True);self.assertEqual(n.checkpoint_manifest(),manifest)
  for changes in ({'joint_object_fusion':1},{'status_separated_pooling':True},{'attribute_record_mlp':True},{'owner_detail_gate':True}):
   with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,**changes))
if __name__=='__main__':unittest.main()
