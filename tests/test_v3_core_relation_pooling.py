"""Independent relation pooling retains V7 shared field encoding."""
import unittest
import torch
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from training.semantic_object_encoder import RelationCoreObjectEncoder
from tests import test_v3_relation_object_pooling as relation_tests
from tests.test_v3_uniform_initialization import two_choices

class CoreRelationPoolingTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self,enabled=True):
  args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual']
  return build_model(parse_arguments(args+(['--relation-object-pooling'] if enabled else [])))
 def test_common_parameters_and_shared_frontend(self):
  torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh()
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
  self.assertEqual(sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters()),131968)
  self.assertIsInstance(b.backbone.shared_encoder,RelationCoreObjectEncoder)
  self.assertFalse(hasattr(b.backbone.shared_encoder,'record_network'))
 def test_complete_partition(self):
  helper=relation_tests.RelationObjectPoolingTests();helper.fresh=lambda:self.fresh()
  helper.test_complete_edge_partition_including_unknown_branch_and_duplicate_children()
 def test_generic_and_complete_field_records_unchanged(self):
  torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh()
  roots=[{'arbitrary':['未知',True,{'ordered':[2,1]}]},dict(name='hp',branch='dynamic',status='known',value_type='number',value=.7),{},[],None]
  x=a.backbone.shared_encoder(roots);y=b.backbone.shared_encoder(roots);torch.testing.assert_close(x,y,atol=0,rtol=0)
  x[:,0].sum().backward();y[:,0].sum().backward()
  for k,p in a.backbone.shared_encoder.named_parameters():
   q=dict(b.backbone.shared_encoder.named_parameters())[k]
   if p.grad is not None and p.grad.abs().max()>0:torch.testing.assert_close(p.grad,q.grad,atol=1e-6,rtol=1e-5)
 def test_nested_order_multiplicity_and_gradient(self):
  helper=relation_tests.RelationObjectPoolingTests();a=helper.nested();from copy import deepcopy
  b=deepcopy(a);b['attributes'].reverse();b['configuration'].reverse();c=deepcopy(a);c['configuration']=c['configuration'][:1]
  enc=self.fresh().backbone.shared_encoder;x=enc.encode_typed([a,b,c]);torch.testing.assert_close(x[0],x[1],atol=3e-6,rtol=1e-5);self.assertGreater((x[0]-x[2]).abs().max().item(),1e-5);x[:,0].sum().backward()
  for p in [enc.relation_group[0].weight,enc.relation_fusion[0].weight,enc.basic_network[0].weight,enc.detail_scale]:self.assertGreater(p.grad.abs().max().item(),0)
 def test_heads_masks_replay_and_manifest(self):
  m=self.fresh();obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():pred=m.parallel_predictions(obs)
  torch.testing.assert_close(pred['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
  q=pred['quantity'].softmax(-1)
  for i,n in enumerate(pred['rows']['arrays']['maximum']):torch.testing.assert_close(q[i,:n],torch.full((n,),1/n),atol=1e-7,rtol=1e-6);self.assertTrue((q[i,n:]==0).all())
  sampled=[m.act_batch([o])[0] for o in obs];lp=m.evaluate_batch(obs,[x[0] for x in sampled])[0];torch.testing.assert_close(lp.detach(),torch.tensor([x[1] for x in sampled]),atol=1e-5,rtol=1e-6)
  manifest=m.checkpoint_manifest();restored=policy_from_manifest(manifest);restored.load_state_dict(m.state_dict(),strict=True);self.assertEqual(restored.checkpoint_manifest(),manifest)
