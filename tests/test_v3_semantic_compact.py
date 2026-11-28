"""Complete semantic compilation and unchanged old-model behavior."""
from copy import deepcopy
import pickle
import unittest
import torch
from training.semantic_object_encoder import compact_objects,expand_objects,SemanticObjectEncoder
from training.v3_set_encoder import JsonSet,KeyedObject,typed_json
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices
from coc_battle.entity_schema import type_vocabulary

class SemanticCompactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def fresh(self):return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-compact']))
    def test_structural_roundtrip_nested_recall_duplicates_and_unknown_values(self):
        o=fixture();hero=deepcopy(o['typed_entities']['entities'][0]);hero['configuration']=[deepcopy(hero)]
        spell=deepcopy(o['typed_entities']['resources'][0]);spell['configuration']=[hero,hero]
        converted=typed_json([spell])
        # Preserve arbitrary details beyond the typed schema as generic JSON.
        converted.append({'new_key':['中文',None,False,{},[],1.5,{'deep':[1,2,2]}]})
        compact=compact_objects(converted);self.assertIsInstance(compact[0],KeyedObject)
        self.assertEqual(expand_objects(compact),converted)
        configs=[v for k,v in compact[0].fields if k=='configuration']
        self.assertEqual(len(configs),2);self.assertIs(configs[0],configs[1])
    def test_empty_collections_and_generic_objects_remain_distinct(self):
        entity={'type':'catalog:0','kind':'configuration','role':'root','attributes':JsonSet(()),'configuration':JsonSet(())}
        encoder=self.fresh().backbone.shared_encoder
        compiled=compact_objects([entity])[0]
        self.assertIn(('attributes#count',0),compiled.fields)
        self.assertEqual(expand_objects([compiled]),[entity])
        a,b=encoder([entity,{'type':'catalog:0','kind':'configuration','role':'root'}])
        self.assertGreater((a-b).abs().max().item(),1e-5)
    def test_unknown_extra_fields_and_ordered_arrays_are_not_pruned(self):
        entity=typed_json([fixture()['typed_entities']['entities'][0]])[0]
        entity['extra']={'ordered':[2,1,2],'unknown':'新字段'}
        comp=compact_objects([entity]);self.assertIsInstance(comp[0],dict)
        self.assertEqual(expand_objects(comp),[entity])
        encoder=self.fresh().backbone.shared_encoder
        changed=deepcopy(entity);changed['extra']['ordered']=[1,2,2]
        a,b=encoder([entity,changed]);self.assertGreater((a-b).abs().max().item(),1e-6)
    def test_native_input_roundtrip_fewer_levels_and_exact_ids(self):
        from training.unified_transport import prepare
        o=prepare(fixture(),{});roots=list(o['typed_entities']['entities'])+list(o['typed_entities']['resources'])
        json=typed_json(roots);encoder=self.fresh().backbone.shared_encoder
        old=build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-hybrid'])).backbone.shared_encoder
        self.assertEqual(expand_objects(compact_objects(json)),json)
        self.assertLess(len(encoder.pack(json)['schedule']),len(old.pack(json)['schedule']))
        self.assertTrue(all('catalog:'+str(i) in encoder.symbol_ids for i in type_vocabulary()))
    def test_topology_factory_uniform_heads_and_replay_gradient(self):
        m=self.fresh();saved=m.checkpoint_manifest();policy_from_manifest(saved).load_state_dict(m.state_dict(),strict=True)
        self.assertEqual(len(m.backbone.encoder.layers),3);self.assertFalse(m.config.spatial_branch)
        self.assertIsInstance(m.backbone.shared_encoder,SemanticObjectEncoder)
        o=two_choices('battle')
        with torch.no_grad():p=m.parallel_predictions([o])
        torch.testing.assert_close(p['choice'].softmax(-1)[0],torch.tensor([.5,.5]))
        result=m.act_batch([o])[0];lp,_,ent=m.evaluate_batch([o],[result[0]])
        torch.testing.assert_close(lp.detach(),torch.tensor([result[1]]),atol=1e-5,rtol=1e-6)
        # Inspect complete input-feature gradients rather than uniform terminal maps.
        m.zero_grad(set_to_none=True);memory,_=m.memory_batch([o]);memory[0,0,0].backward()
        self.assertIsNotNone(m.backbone.shared_encoder.known_symbols.weight.grad)
        self.assertIsNotNone(m.backbone.core_encoder.base[0].weight.grad)
    def test_repeated_members_affect_representation_and_cycles_rejected(self):
        x=typed_json([fixture()['typed_entities']['entities'][0]])[0];y=deepcopy(x)
        y['configuration']=JsonSet((deepcopy(x),deepcopy(x)))
        z=deepcopy(x);z['configuration']=JsonSet((deepcopy(x),))
        encoder=self.fresh().backbone.shared_encoder;a,b=encoder([y,z]);self.assertGreater((a-b).abs().max().item(),1e-6)
        cyclic={};cyclic['self']=cyclic
        with self.assertRaises(ValueError):compact_objects([cyclic])

    def test_optional_scene_token_keeps_global_information_and_head_contract(self):
        m=build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-compact','--fusion-scene-token']))
        o=fixture();memory,valid=m.memory_batch([o])
        self.assertEqual(int(valid.sum()),len(o['typed_entities']['entities'])+len(o['typed_entities']['resources'])+2)
        self.assertEqual(m.backbone.last_layout['global_tokens'],1)
        self.assertEqual(m.backbone.last_layout['scene_tokens'],1)
        saved=m.checkpoint_manifest();self.assertTrue(saved['architecture']['fusion_scene_token'])
        policy_from_manifest(saved).load_state_dict(m.state_dict(),strict=True)
        with torch.no_grad():result=m.act_batch([o])[0]
        lp=m.evaluate_batch([o],[result[0]])[0]
        torch.testing.assert_close(lp.detach(),torch.tensor([result[1]]),atol=1e-5,rtol=1e-6)
        changed=deepcopy(o);changed['context']['clock']+=100
        other,_=m.memory_batch([changed]);self.assertGreater((memory-other).abs().max().item(),1e-6)

    def test_same_nested_object_compiles_consistently_inside_attribute_arrays(self):
        hero=typed_json([fixture()['typed_entities']['entities'][0]])[0]
        spell=typed_json([fixture()['typed_entities']['resources'][0]])[0]
        field=dict(name='nested_payload',branch='dynamic',status='known',value_type='vector',value=[hero])
        spell['attributes']=JsonSet((field,));spell['configuration']=JsonSet((hero,))
        compiled=compact_objects([spell])[0]
        attribute=next(v for k,v in compiled.fields if k=='attributes')
        child=next(v for k,v in compiled.fields if k=='configuration')
        self.assertIsInstance(child,KeyedObject);self.assertIs(attribute['value'][0],child)
        self.assertEqual(expand_objects([compiled]),[spell])
