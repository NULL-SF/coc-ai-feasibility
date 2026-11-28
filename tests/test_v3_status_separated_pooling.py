"""Status routing preserves all records, ownership, gradients and old actors."""
from copy import deepcopy
from dataclasses import replace
import unittest
import numpy as np
import torch
from coc_battle.entity_schema import attr
from coc_battle.entity_observation import node
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from training.unified_parallel_policy import UnifiedParallelPolicy
from training.v3_set_encoder import typed_json
from training.semantic_object_encoder import compact_objects,expand_objects
from tests.test_v3_uniform_initialization import two_choices

class StatusSeparatedPoolingTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self,enabled=True):
  args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual']
  return build_model(parse_arguments(args+(['--status-separated-pooling'] if enabled else [])))
 def nested(self):
  child=node(28000000,'unit',attributes=[attr('hp',100)])
  future=dict(key='future_field',key_id=10000,branch='future',status='future_status',value_type='number',value=9,raw_value=9)
  return node(26000017,'resource',attributes=[attr('hp',100),attr('x',None,status='unknown'),attr('y',None,status='not_applicable'),future],children=[child,child])
 def test_partition_once_and_full_roundtrip(self):
  enc=self.fresh().backbone.shared_encoder;roots=typed_json([self.nested()],owner=enc);self.assertEqual(expand_objects(compact_objects(roots)),roots)
  packed=enc.pack(roots);found=False
  for step in packed['schedule']:
   if 'status_rows' not in step:continue
   offsets=np.r_[0,np.cumsum(step['sizes'])];expected=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in step['status_rows']])
   np.testing.assert_array_equal(np.sort(step['status_edges']),expected);self.assertEqual(len(np.unique(step['status_edges'])),len(expected))
   for j,row in enumerate(step['status_rows']):
    if step['node_ids'][row]==packed['indices'][0]:np.testing.assert_array_equal(step['status_lengths'].reshape(-1,2)[j],[8,3]);found=True
  self.assertTrue(found)
 def test_all_old_weights_and_heads_keep_exact_initialization(self):
  torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh()
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
  self.assertEqual(sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters()),128)
  self.assertEqual(len(b.backbone.encoder.layers),3)
 def test_generic_json_and_all_known_objects_keep_control_features(self):
  torch.manual_seed(17);a=self.fresh(False).backbone.shared_encoder;torch.manual_seed(17);b=self.fresh().backbone.shared_encoder
  roots=[{'a':['hello',2,{'x':[1,2]}]},[],None]
  torch.testing.assert_close(a(roots),b(roots),atol=0,rtol=0)
  obj=node(4000000,'unit',attributes=[attr('hp',100),attr('x',1)])
  torch.testing.assert_close(a.encode_typed([obj]),b.encode_typed([obj]),atol=3e-6,rtol=1e-5)
 def test_nonknown_records_affect_features_and_receive_gradient(self):
  enc=self.fresh().backbone.shared_encoder;a=self.nested();b=deepcopy(a);b['attributes'][-1]['key']='another_future_field'
  c=deepcopy(a);c['attributes'][1]=attr('x',None,status='not_applicable')
  x=enc.encode_typed([a,b,c]);self.assertTrue(torch.isfinite(x).all())
  for j in (1,2):self.assertGreater(float((x[0]-x[j]).abs().max().detach()),1e-6)
  x[:,0].sum().backward();self.assertGreater(float(enc.status_detail_scale.grad.abs().max()),0);self.assertGreater(float(enc.aggregate[0].weight.grad.abs().max()),0)
 def test_unordered_children_and_multiplicity(self):
  enc=self.fresh().backbone.shared_encoder;a=self.nested();b=deepcopy(a);b['attributes'].reverse();b['configuration'].reverse();c=deepcopy(a);c['configuration']=c['configuration'][:1]
  x=enc.encode_typed([a,b,c]);torch.testing.assert_close(x[0],x[1],atol=3e-6,rtol=1e-5);self.assertGreater(float((x[0]-x[2]).abs().max().detach()),1e-5)
 def test_uniform_heads_masks_and_replay(self):
  m=self.fresh();obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():p=m.parallel_predictions(obs)
  torch.testing.assert_close(p['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
  for i,n in enumerate(p['rows']['arrays']['maximum']):
   q=p['quantity'][i].softmax(-1);torch.testing.assert_close(q[:n],torch.full((n,),1/n),atol=1e-7,rtol=1e-6);self.assertTrue((q[n:]==0).all())
  samples=[m.act_batch([o])[0] for o in obs];lp=m.evaluate_batch(obs,[s[0] for s in samples])[0];torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6)
 def test_manifest_strict_restore_and_guards(self):
  for enabled in (False,True):
   m=self.fresh(enabled);manifest=m.checkpoint_manifest();self.assertEqual('status_separated_pooling' in manifest['architecture'],enabled);n=policy_from_manifest(manifest);n.load_state_dict(m.state_dict(),strict=True);self.assertEqual(n.checkpoint_manifest(),manifest)
  with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,status_separated_pooling=1))
  with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,attribute_record_mlp=True))
if __name__=='__main__':unittest.main()
