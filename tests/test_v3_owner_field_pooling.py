"""Owner-conditioned member pooling keeps complete inputs and initial behavior."""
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

class OwnerFieldPoolingTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self,enabled=True):
  args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual']
  return build_model(parse_arguments(args+(['--owner-field-pooling'] if enabled else [])))
 def nested(self):
  child=node(28000000,'unit',attributes=[attr('hp',100),attr('x',None,status='unknown')])
  return node(26000017,'resource',attributes=[attr('hp',300),attr('y',None,status='not_applicable')],children=[child,child])
 def test_common_initial_weights_features_and_gradients_are_control_equivalent(self):
  torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh()
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
  self.assertEqual(sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters()),16512)
  roots=[self.nested(),node(4000000,'unit',attributes=[attr('hp',50)])]
  x=a.backbone.shared_encoder.encode_typed(roots);y=b.backbone.shared_encoder.encode_typed(roots);torch.testing.assert_close(x,y,atol=0,rtol=0)
  x[:,0].sum().backward();y[:,0].sum().backward()
  for name,p in a.named_parameters():
   q=dict(b.named_parameters())[name]
   if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=1e-6,rtol=1e-5)
  self.assertGreater(float(b.backbone.shared_encoder.owner_field_query.weight.grad.abs().max()),0)
 def test_learned_queries_preserve_ownership_batch_order_and_multiplicity(self):
  enc=self.fresh().backbone.shared_encoder
  with torch.no_grad():enc.owner_field_query.weight.normal_(std=.1)
  a=self.nested();b=node(4000000,'resource',attributes=deepcopy(a['attributes']),children=deepcopy(a['configuration']));c=deepcopy(a);c['configuration']=c['configuration'][:1]
  x=enc.encode_typed([a,b,c,a]);torch.testing.assert_close(x[0],x[3],atol=0,rtol=0)
  for i in (1,2):self.assertGreater(float((x[0]-x[i]).abs().max().detach()),1e-5)
  y=enc.encode_typed([c,b,a]);torch.testing.assert_close(x[0],y[2],atol=3e-6,rtol=1e-5)
 def test_generic_and_anchorless_inputs_unaffected_by_owner_projection(self):
  torch.manual_seed(17);a=self.fresh(False).backbone.shared_encoder;torch.manual_seed(17);b=self.fresh().backbone.shared_encoder
  with torch.no_grad():b.owner_field_query.weight.normal_(std=.5);b.owner_field_query.bias.fill_(.2)
  roots=[{'arbitrary':['未知',True,{'ordered':[2,1]}]},[],None];torch.testing.assert_close(a(roots),b(roots),atol=0,rtol=0)
  ctx=node(0,'configuration',attributes=[attr('ability_ready',True)]);torch.testing.assert_close(a.encode_typed([ctx]),b.encode_typed([ctx]),atol=0,rtol=0)
 def test_complete_statuses_unknown_fields_and_set_permutation(self):
  enc=self.fresh().backbone.shared_encoder;a=self.nested();b=deepcopy(a);b['attributes'].reverse();b['configuration'].reverse();c=deepcopy(a);c['attributes'][1]=attr('y',None,status='unknown')
  x=enc.encode_typed([a,b,c]);torch.testing.assert_close(x[0],x[1],atol=3e-6,rtol=1e-5);self.assertGreater(float((x[0]-x[2]).abs().max().detach()),1e-5)
  u={'future':{'payload':[1,2,3]}};v=deepcopy(u);v['future']['payload'].reverse();z=enc([u,v]);self.assertGreater(float((z[0]-z[1]).abs().max().detach()),1e-5)
 def test_complete_head_inputs_start_exactly_as_control(self):
  torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh();obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():x=a.parallel_predictions(obs);y=b.parallel_predictions(obs)
  for key in ('contexts','choice','quantity','position'):
   if isinstance(x[key],torch.Tensor):torch.testing.assert_close(x[key],y[key],atol=0,rtol=0)
 def test_uniform_legal_heads_and_replay(self):
  m=self.fresh();obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():p=m.parallel_predictions(obs)
  torch.testing.assert_close(p['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
  for i,n in enumerate(p['rows']['arrays']['maximum']):
   q=p['quantity'][i].softmax(-1);torch.testing.assert_close(q[:n],torch.full((n,),1/n),atol=1e-7,rtol=1e-6);self.assertTrue((q[n:]==0).all())
  samples=[m.act_batch([o])[0] for o in obs];lp=m.evaluate_batch(obs,[s[0] for s in samples])[0];torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6)
 def test_strict_restore_and_incompatible_flags(self):
  for enabled in (False,True):
   m=self.fresh(enabled);manifest=m.checkpoint_manifest();self.assertEqual('owner_field_pooling' in manifest['architecture'],enabled);n=policy_from_manifest(manifest);n.load_state_dict(m.state_dict(),strict=True);self.assertEqual(n.checkpoint_manifest(),manifest)
  for changes in ({'owner_field_pooling':1},{'status_separated_pooling':True},{'joint_object_fusion':True},{'attribute_record_mlp':True},{'owner_detail_gate':True}):
   with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,**changes))
if __name__=='__main__':unittest.main()
