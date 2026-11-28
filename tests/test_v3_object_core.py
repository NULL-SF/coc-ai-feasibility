"""Direct basic residuals at every typed object, with complete detail input."""
from copy import deepcopy
import pickle
import unittest
import numpy as np
import torch
from coc_battle.entity_schema import attr,KEYS
from coc_battle.entity_observation import node
from training.v3_set_encoder import typed_json,TypedObject
from training.semantic_object_encoder import ObjectCoreEncoder,SemanticObjectEncoder,compact_objects,expand_objects
from training.unified_transport import prepare
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices

class ObjectCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def fresh(self):return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token']))
    def test_raw_numeric_base_features_equal_and_original_fields_complete(self):
        m=self.fresh();enc=m.backbone.shared_encoder;o=fixture();raw=o['typed_entities']['entities'];numeric=prepare(o,{})['typed_entities']['entities']
        a=typed_json(raw,owner=enc);b=typed_json(numeric,owner=enc);plain=typed_json(raw)
        self.assertEqual(a,plain);self.assertTrue(all(isinstance(x,TypedObject) for x in a))
        self.assertEqual([x.basic for x in a],[x.basic for x in b])
        self.assertEqual(pickle.loads(pickle.dumps(a))[0].basic,a[0].basic)
        compiled=compact_objects(a);restored=expand_objects(compiled)
        self.assertEqual(restored,a);self.assertEqual(restored[0].basic,a[0].basic)
    def test_nested_recalled_hero_uses_same_basic_projection(self):
        m=self.fresh();enc=m.backbone.shared_encoder;hero=deepcopy(fixture()['typed_entities']['entities'][0]);spell=deepcopy(fixture()['typed_entities']['resources'][0]);spell['configuration']=[hero,hero]
        converted=typed_json([spell],owner=enc);child=converted[0]['configuration'].members[0]
        packed=enc.pack(converted);matches=[i for i,meta in enumerate(packed['basic_meta']) if tuple(meta)==tuple(child.basic[:3])]
        self.assertTrue(matches);self.assertTrue(any(np.array_equal(packed['basic_numeric'][i],np.asarray(child.basic[3:],dtype=np.float32)) for i in matches))
        cfg=[v for k,v in compact_objects(converted)[0].fields if k=='configuration'];self.assertIs(cfg[0],cfg[1])
        self.assertTrue(any('basic_rows' in s for s in packed['schedule']))
    def test_new_runtime_details_affect_features_and_receive_gradients(self):
        m=self.fresh();o=fixture();changed=deepcopy(o);changed['typed_entities']['entities'][0]['attributes'].append(attr('effect_remaining_ms',1200))
        a,_=m.memory_batch([o]);b,_=m.memory_batch([changed]);self.assertGreater((a-b).abs().max().item(),1e-6)
        m.zero_grad(set_to_none=True);b[0,1,0].backward();enc=m.backbone.shared_encoder
        self.assertIsNotNone(enc.basic_network[0].weight.grad);self.assertGreater(enc.basic_network[0].weight.grad.abs().max().item(),0)
        self.assertIsNotNone(enc.detail_scale.grad);self.assertGreater(enc.detail_scale.grad.abs().max().item(),0)
        self.assertIsNotNone(enc.known_symbols.weight.grad)
    def test_context_without_basic_anchor_keeps_full_detail_strength(self):
        enc=self.fresh().backbone.shared_encoder;reference=SemanticObjectEncoder(width=128,typed_attributes=True)
        state=enc.state_dict();reference.load_state_dict({k:state[k] for k in reference.state_dict()},strict=True)
        context=node(kind='context',attributes=[attr('stars',1),attr('remaining_seconds',100)])
        a=enc.encode_typed([context]);b=reference.encode_typed([context]);torch.testing.assert_close(a,b,atol=0,rtol=0)
        packed=enc.pack(typed_json([context],owner=enc));self.assertTrue(all('basic_rows' not in s for s in packed['schedule']))
    def test_unknown_metadata_remains_in_complete_path(self):
        m=self.fresh();a=fixture();b=deepcopy(a)
        b['typed_entities']['entities'][0].update(kind='future_kind',role='future_role')
        b['typed_entities']['entities'][0]['attributes'].append(dict(key='future_field',key_id=10000,status='known',branch='future_branch',value_type='number',value=12,raw_value=123))
        x,_=m.memory_batch([a]);y,_=m.memory_batch([b]);self.assertTrue(torch.isfinite(y).all());self.assertGreater((x-y).abs().max().item(),1e-6)
    def test_topology_uniform_heads_strict_restore_and_replay(self):
        m=self.fresh();self.assertIsInstance(m.backbone.shared_encoder,ObjectCoreEncoder);self.assertFalse(hasattr(m.backbone,'core_encoder'));self.assertEqual(len(m.backbone.encoder.layers),3)
        saved=m.checkpoint_manifest();restored=policy_from_manifest(saved);restored.load_state_dict(m.state_dict(),strict=True)
        for phase in ('draft','battle'):
            o=two_choices(phase)
            with torch.no_grad():p=m.parallel_predictions([o])
            torch.testing.assert_close(p['choice'].softmax(-1)[0],torch.tensor([.5,.5]));torch.testing.assert_close(p['quantity'].softmax(-1)[1],torch.full((5,),.2))
            sample=m.act_batch([o])[0];lp=m.evaluate_batch([o],[sample[0]])[0];torch.testing.assert_close(lp.detach(),torch.tensor([sample[1]]),atol=1e-5,rtol=1e-6)

    def test_not_applicable_unknown_and_missing_are_preserved_distinctly(self):
        m=self.fresh();enc=m.backbone.shared_encoder;root=deepcopy(fixture()['typed_entities']['entities'][0])
        root['attributes'].append(attr('ability_ready',None,status='not_applicable'))
        converted=typed_json([root],owner=enc)[0]
        fields=converted['attributes'].members
        self.assertEqual(len(fields),len(root['attributes']))
        self.assertTrue(any(f['name']=='ability_ready' and f['status']=='not_applicable' for f in fields))
        unknown=deepcopy(root);unknown['attributes'][-1]=attr('ability_ready',None,status='unknown')
        a,b=enc.encode_typed([root,unknown]);self.assertGreater((a-b).abs().max().item(),1e-6)
        self.assertEqual(expand_objects(compact_objects([converted])),[converted])

    def test_extra_control_fields_reach_model_without_wrapping_global_context(self):
        from torch import nn
        from unittest.mock import patch
        class Passthrough(nn.Module):
            def forward(self,x,**kw):return x
        m=self.fresh();a=fixture();b=deepcopy(a);b['context']['future_control']={'complete':[1,2,3]}
        with patch.object(m.backbone,'encoder',Passthrough()):
            x,_=m.memory_batch([a]);y,_=m.memory_batch([b])
        self.assertGreater((x[:,0]-y[:,0]).abs().max().item(),1e-6)
        torch.testing.assert_close(x[:,-1],y[:,-1],atol=2e-6,rtol=1e-5)
