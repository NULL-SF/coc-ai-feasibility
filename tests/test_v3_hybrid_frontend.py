"""Hybrid core/detail frontend keeps full generic inputs and policy contracts."""
from copy import deepcopy
import unittest
import torch
from training.unified_run import parse_arguments,build_model
from training.unified_policy import policy_from_manifest
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices,score_outputs
from coc_battle.entity_schema import attr
from coc_battle.entity_observation import node

class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def fresh(self):return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-hybrid']))
    def test_checkpoint_topology_and_unchanged_output_structure(self):
        m=self.fresh();old=build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-entity']))
        self.assertEqual(len(m.backbone.encoder.layers),3);self.assertFalse(m.config.spatial_branch)
        self.assertEqual(set(score_outputs(m)),set(score_outputs(old)))
        for name in ('choice_head','quantity_head','position_head'):
            a=getattr(m,name).state_dict();b=getattr(old,name).state_dict()
            self.assertEqual({k:tuple(v.shape) for k,v in a.items()},{k:tuple(v.shape) for k,v in b.items()})
        saved=m.checkpoint_manifest();restored=policy_from_manifest(saved);restored.load_state_dict(m.state_dict(),strict=True)
        self.assertEqual(restored.checkpoint_manifest(),saved)
    def test_full_generic_detail_changes_reach_object_and_both_paths_learn(self):
        m=self.fresh();a=fixture();b=deepcopy(a)
        # raw_value is absent from the v2 numeric shortcut; only full v3 sees it.
        b['typed_entities']['entities'][0]['attributes'][2]['raw_value']=456
        a['typed_entities']['entities'][0]['attributes'][2]['raw_value']=123
        x,_=m.memory_batch([a]);y,_=m.memory_batch([b])
        self.assertGreater((x-y).abs().max().item(),1e-6)
        x[0,0,0].backward()
        self.assertIsNotNone(m.backbone.core_encoder.base[0].weight.grad)
        self.assertIsNotNone(m.backbone.shared_encoder.numbers[0].weight.grad)
        self.assertGreater(m.backbone.detail_scale.grad.abs().max().item(),0)
    def test_nested_recall_and_uniform_replay(self):
        m=self.fresh();o=two_choices('battle')
        # Reuse valid known kinds from fixture, retaining arbitrary nested depth.
        hero=deepcopy(o['typed_entities']['entities'][0]);hero['configuration']=[deepcopy(hero)]
        o['typed_entities']['resources'][0]['configuration']=[hero]
        with torch.no_grad():p=m.parallel_predictions([o])
        torch.testing.assert_close(p['choice'].softmax(-1)[0],torch.tensor([.5,.5]))
        result=m.act_batch([o])[0];lp=m.evaluate_batch([o],[result[0]])[0]
        torch.testing.assert_close(lp.detach(),torch.tensor([result[1]]),atol=1e-5,rtol=1e-6)
    def test_training_cache_multiple_backward_and_mutation(self):
        m=self.fresh();o=fixture();m.begin_training_inputs()
        for _ in range(2):
            m.zero_grad(set_to_none=True);x,v=m.memory_batch([o]);x[0,0,0].backward()
        stats=m.end_training_inputs();self.assertGreater(stats['core']['hits'],0)

    def test_unknown_attribute_stays_in_detail_without_breaking_core(self):
        m=self.fresh();a=fixture();b=deepcopy(a)
        b['typed_entities']['entities'][0]['attributes'].append(dict(key='new_unknown_hp_detail',key_id=10000,branch='extra',status='known',value_type='number',value=42))
        x,_=m.memory_batch([a]);y,_=m.memory_batch([b])
        self.assertGreater((x-y).abs().max().item(),1e-6)

    def test_core_projection_equal_original_on_supported_input(self):
        from training.hybrid_frontend import core_projection
        from training.unified_transport import prepare
        m=self.fresh();o=prepare(fixture(),{})
        roots=o['typed_entities']['entities']+o['typed_entities']['resources']+[o['typed_entities']['context']]
        enc=m.backbone.core_encoder
        a=enc(roots);b=enc(core_projection(roots,enc))
        torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_core_cache_is_enabled_and_parameter_mutation_invalidates(self):
        from unittest.mock import patch
        from training.hybrid_frontend import core_projection
        m=self.fresh();o=fixture();enc=m.backbone.core_encoder
        roots=core_projection(o['typed_entities']['entities'],enc)
        self.assertTrue(all(len(n.digest)==32 for n in roots))
        with torch.no_grad(),patch.object(enc,'_inference_roots',wraps=enc._inference_roots) as cached:
            a=enc(roots);b=enc(roots)
            self.assertEqual(cached.call_count,2)
            torch.testing.assert_close(a,b,atol=0,rtol=0)
            previous=enc._cache_signature
            enc.types.weight.add_(.001)
            enc(roots);self.assertNotEqual(previous,enc._cache_signature)
    def test_projection_cache_fix_preserves_forward_and_gradients(self):
        import zlib
        from training.hybrid_frontend import core_projection
        from training.unified_transport import prepare
        def without_digest(n):
            return n._replace(blob=zlib.decompress(n.blob),children=tuple(without_digest(c) for c in n.children),digest=b'')
        m=self.fresh();enc=m.backbone.core_encoder
        reference=deepcopy(enc);o=prepare(fixture(),{})
        roots=o['typed_entities']['entities']+o['typed_entities']['resources']
        projected=core_projection(roots,enc)
        x=enc(projected);y=reference([without_digest(n) for n in projected])
        torch.testing.assert_close(x,y,atol=0,rtol=0)
        x[:,0].sum().backward();y[:,0].sum().backward()
        for (name,a),(other,b) in zip(enc.named_parameters(),reference.named_parameters()):
            self.assertEqual(name,other)
            self.assertEqual(a.grad is None,b.grad is None)
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=0,rtol=0)

    def test_native_numeric_nodes_are_reused_without_unpacking_blobs(self):
        from training.hybrid_frontend import core_projection
        from training.unified_transport import prepare
        m=self.fresh();o=prepare(fixture(),{})
        roots=o['typed_entities']['entities']+o['typed_entities']['resources']
        projected=core_projection(roots,m.backbone.core_encoder)
        self.assertTrue(all(a is b for a,b in zip(roots,projected)))
    def test_unsupported_native_category_uses_complete_detail_fallback(self):
        from training.hybrid_frontend import core_projection
        from training.unified_transport import prepare
        from coc_battle.entity_schema import KEYS
        m=self.fresh();o=fixture()
        o['typed_entities']['entities'][0]['attributes'].append(dict(key='source',key_id=KEYS['source'],branch='dynamic',status='known',value_type='category',value=999999,raw_value='previously_unregistered_category'))
        numeric=prepare(o,{})
        original=numeric['typed_entities']['entities'][0]
        projected=core_projection([original],m.backbone.core_encoder)[0]
        self.assertIsNot(projected,original)
        memory,valid=m.memory_batch([numeric]);self.assertTrue(torch.isfinite(memory).all())

    def test_unregistered_raw_kind_and_role_remain_in_detail(self):
        m=self.fresh();a=fixture();b=deepcopy(a)
        b['typed_entities']['entities'][0].update(kind='future_kind',role='future_role')
        x,_=m.memory_batch([a]);y,_=m.memory_batch([b])
        self.assertTrue(torch.isfinite(y).all())
        self.assertGreater((x-y).abs().max().item(),1e-6)
