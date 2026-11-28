"""Complete small control JSON residual, exact default and unit initialization."""
import unittest,pickle,json
from copy import deepcopy
from dataclasses import replace
import torch
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from training.unified_parallel_policy import UnifiedParallelPolicy
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices

class V2ControlDetailsTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def fresh(self,enabled=True):
  return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-v2','--fusion-scene-token']+(['--v2-control-details'] if enabled else [])))
 def observation(self):
  o=fixture();o['context']=dict(o.get('context',{}),native_limiter={'interval':14285,'window':142850,'previous':50005,'enabled':True,'clock':10},future={'未知字段':['a',2,False,None]});return o
 def test_common_weights_hidden_values_and_candidates_exact(self):
  torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh()
  for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
  obs=[self.observation()];candidates=obs[0]['typed_entities']['resources']
  with torch.no_grad():x=a.backbone.forward_with_candidates(obs,candidates);y=b.backbone.forward_with_candidates(obs,candidates)
  for left,right in zip(x,y):torch.testing.assert_close(left,right,atol=0,rtol=0)
  self.assertEqual(sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters()),26720)
 def test_complete_control_object_received_without_mutation(self):
  m=self.fresh();obs=[self.observation()];before=pickle.dumps(obs,protocol=5);captured=[]
  hook=m.backbone.control_detail_encoder.register_forward_pre_hook(lambda module,args:captured.append(deepcopy(args[0])))
  m.memory_batch(obs);hook.remove();self.assertEqual(pickle.dumps(obs,protocol=5),before)
  self.assertEqual(captured[0],[dict(obs[0]['context'],phase=obs[0]['phase'],command_budget=obs[0].get('command_budget',0))])
 def test_limiter_and_future_nested_payload_change_learned_residual(self):
  m=self.fresh();enc=m.backbone.control_detail_encoder;o=self.observation();variants=[]
  for key in o['context']['native_limiter']:
   v=deepcopy(o);value=v['context']['native_limiter'][key];v['context']['native_limiter'][key]=not value if isinstance(value,bool) else value*2+1;variants.append(v)
  v=deepcopy(o);v['context']['future']['未知字段'].reverse();variants.append(v)
  roots=[dict(v['context'],phase=v['phase'],command_budget=v.get('command_budget',0)) for v in [o]+variants];features=enc(roots)
  for row in features[1:]:self.assertGreater(float((row-features[0]).detach().abs().max()),1e-6)
  with torch.no_grad():m.backbone.control_detail_projection.weight.normal_(std=.05)
  memory,_=m.memory_batch([o]+variants);memory[:,0,0].sum().backward();self.assertGreater(float(enc.numbers[0].weight.grad.abs().max()),0);self.assertGreater(float(enc.bytes.weight.grad.abs().max()),0)
 def test_projection_learns_from_exact_zero_initialization(self):
  m=self.fresh();p=m.backbone.control_detail_projection;self.assertEqual(float(p.weight.detach().abs().max()),0);memory,_=m.memory_batch([self.observation()]);memory[:,0,0].sum().backward();self.assertGreater(float(p.weight.grad.abs().max()),0)
 def test_uniform_heads_and_replay(self):
  m=self.fresh();obs=[two_choices('draft'),two_choices('battle')]
  with torch.no_grad():p=m.parallel_predictions(obs)
  torch.testing.assert_close(p['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
  samples=[m.act_batch([o])[0] for o in obs];m.begin_training_inputs();lp,_,entropy=m.evaluate_batch(obs,[x[0] for x in samples]);torch.testing.assert_close(lp.detach(),torch.tensor([x[1] for x in samples]),atol=1e-5,rtol=1e-6);(-lp-.003*entropy).mean().backward();stats=m.end_training_inputs();self.assertIn('control_detail',stats)
 def test_manifest_and_old_pickle_shape_compatibility(self):
  for enabled in [False,True]:
   m=self.fresh(enabled);man=m.checkpoint_manifest();r=policy_from_manifest(man);r.load_state_dict(m.state_dict(),strict=True);self.assertEqual(r.checkpoint_manifest(),man);self.assertEqual('v2_control_details' in man['architecture'],enabled)
  m=self.fresh(False);del m.backbone.control_detail_encoder;del m.backbone.control_detail_projection
  m.begin_training_inputs();m.memory_batch([self.observation()]);m.end_training_inputs();m.backbone.clear_inference_cache()
  with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,v2_control_details=1))
  with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,frontend_mode='object_core',v2_control_details=True))
