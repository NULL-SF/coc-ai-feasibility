"""Light recursion keeps the original complete graph and later Transformers."""
from copy import deepcopy
import pickle
import tempfile
import unittest
import numpy as np
import torch
from training.v3_set_encoder import RecursiveSetEncoder,GatedRecursiveEncoder,JsonSet
from training.unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
from training.unified_policy import policy_from_manifest
from tests import test_v3_architecture as architecture
from tests import test_v3_efficiency as efficiency


class LightJSONTests(architecture.RecursiveEncodingTests):
    def setUp(self):
        torch.manual_seed(4);self.encoder=GatedRecursiveEncoder(width=32,heads=4,feedforward=64).eval()

    def test_complete_input_graph_matches_original_packer(self):
        original=RecursiveSetEncoder(width=32,heads=4,feedforward=64)
        roots=[{'group':JsonSet(({'hero':{'hp':999,'status':'known','skill_used':False,'gear':[{'level':10}], 'pet':{'hp':78}}},)*2),
                'source':'army','unknown':None,'empty':[],'ordered':[1,2],
                'attribute':{'name':'hp','branch':'dynamic','status':'known','value_type':'number','value':999}}]
        old=original.pack(roots);new=self.encoder.pack(roots)
        def compare(a,b):
            if isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
            elif isinstance(a,dict):
                for k,v in a.items():compare(v,b[k])
            elif isinstance(a,(list,tuple)):
                self.assertEqual(len(a),len(b))
                for x,y in zip(a,b):compare(x,y)
            else:self.assertEqual(a,b)
        compare(old,new)
        self.assertFalse(any(isinstance(m,torch.nn.TransformerEncoderLayer) for m in self.encoder.modules()))

    def test_shared_attributes_preserve_the_complete_packed_graph(self):
        from training.v3_set_encoder import typed_json
        roots=architecture.fixture()['typed_entities']['entities']
        shared=typed_json(roots+roots)
        def expand(value):
            if isinstance(value,dict):return {k:expand(v) for k,v in value.items()}
            if isinstance(value,list):return [expand(v) for v in value]
            if isinstance(value,JsonSet):return JsonSet(tuple(expand(v) for v in value.members))
            return value
        self.assertEqual(pickle.dumps(self.encoder.pack(shared),protocol=5),
                         pickle.dumps(self.encoder.pack(expand(shared)),protocol=5))

    def test_flat_spatial_groups_preserve_outputs_and_gradients(self):
        from training.v3_set_encoder import SetTransformer
        original=SetTransformer(width=32,heads=4,feedforward=64);packed=deepcopy(original)
        sizes=[0,1,3,0,2];a=torch.randn(sum(sizes),32,requires_grad=True);b=a.detach().clone().requires_grad_()
        expected=original(list(torch.split(a,sizes)));actual=packed(b,sizes=sizes)
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
        actual.square().sum().backward();expected.square().sum().backward()
        torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-6)
        for p,q in zip(original.parameters(),packed.parameters()):
            torch.testing.assert_close(p.grad,q.grad,atol=1e-6,rtol=1e-6)


class LightEfficiencyTests(efficiency.V3EfficiencyTests):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(15)
        self.model=UnifiedV3Policy(UnifiedV3Config(encoder_layers=1,decoder_layers=1,recursive_encoder='gated'))

    def test_old_new_checkpoint_identity_and_later_layers(self):
        old=UnifiedV3Policy();new=UnifiedV3Policy(UnifiedV3Config(recursive_encoder='gated'))
        self.assertEqual(new.checkpoint_manifest()['network_version'],'set-spatial-v3-light')
        for model in (old,new):
            restored=policy_from_manifest(model.checkpoint_manifest());restored.load_state_dict(model.state_dict(),strict=True)
        with self.assertRaises(RuntimeError):new.load_state_dict(old.state_dict(),strict=True)
        for path in ('spatial_encoder','resource_interaction','spatial_interaction','encoder'):
            a=getattr(old.backbone,path);b=getattr(new.backbone,path)
            self.assertEqual(type(a),type(b))
            self.assertEqual({k:tuple(v.shape) for k,v in a.state_dict().items()},{k:tuple(v.shape) for k,v in b.state_dict().items()})
        self.assertEqual(type(old.decoder),type(new.decoder))

    def test_nested_recall_and_all_actor_gradients(self):
        # Exercise the exact existing nested recall/input and native action tests.
        helper=architecture.V3PolicyTests()
        helper.model=self.model
        helper.test_raw_values_nested_recall_and_reference_identity()
        helper.test_real_actor_transport_replay_and_three_head_gradients()

    def test_light_training_batches_use_measured_budget(self):
        o=self.observations()[2]
        self.assertEqual(list(self.model.batch_slices([o]*33,training=True)),[(0,32),(32,33)])
        self.assertEqual(list(self.model.batch_slices([o]*33)),[(0,32),(32,33)])

    def test_coordinate_cache_is_exact_and_content_addressed(self):
        from unittest.mock import patch
        from training.v3_backbone import coordinates,_blob_coordinates
        from training.unified_transport import prepare
        o=architecture.fixture();raw=o['typed_entities']['entities'][0]
        numeric=prepare(o)['typed_entities']['entities'][0]
        _blob_coordinates.cache_clear()
        self.assertEqual(coordinates(numeric),coordinates(raw))
        with patch('training.v3_backbone.zlib.decompress',side_effect=AssertionError('Repeated decompression')):
            self.assertEqual(coordinates(numeric),coordinates(raw))
        changed=deepcopy(o)
        changed['typed_entities']['entities'][0]['attributes'][0]['value']=.7
        moved=prepare(changed)['typed_entities']['entities'][0]
        self.assertEqual(coordinates(moved),coordinates(changed['typed_entities']['entities'][0]))
        self.assertNotEqual(coordinates(moved),coordinates(numeric))

    def test_static_spatial_inference_reuse_and_invalidation(self):
        from unittest.mock import patch
        o=architecture.fixture();back=self.model.backbone
        with torch.no_grad():
            back.forward_batch([o])
            changed=deepcopy(o)
            changed['typed_entities']['resources'][0]['attributes'][0]['value']=1
            with patch.object(back,'spatial_compute',wraps=back.spatial_compute) as compute:
                cached=back.forward_batch([changed])[0]
                self.assertEqual(compute.call_count,0)
            back.clear_inference_cache()
            expected=back.forward_batch([changed])[0]
            torch.testing.assert_close(cached,expected,atol=3e-5,rtol=3e-5)
            back.xy[0].weight.add_(.1)
            with patch.object(back,'spatial_compute',wraps=back.spatial_compute) as compute:
                actual=back.forward_batch([changed])[0]
                self.assertEqual(compute.call_count,1)
            back.clear_inference_cache()
            torch.testing.assert_close(actual,back.forward_batch([changed])[0],atol=3e-5,rtol=3e-5)
        self.model.zero_grad()
        back.forward_batch([o])[0].square().mean().backward()
        self.assertIsNotNone(back.xy[0].weight.grad)
        back.to('cpu')
        self.assertFalse(back._spatial_features)

