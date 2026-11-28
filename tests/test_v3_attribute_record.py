"""Complete shared attribute records with compact key/value/metadata channels."""
from copy import deepcopy
import unittest
import numpy as np
import torch
from coc_battle.entity_schema import attr
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from training.semantic_object_encoder import AttributeRecordEncoder,compact_objects,expand_objects
from training.v3_set_encoder import typed_json
from training.unified_transport import prepare
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices
from coc_battle.unified_actions import leaf

class AttributeRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def fresh(self,enabled=True):
        args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual']
        if enabled:args.append('--attribute-record-mlp')
        return build_model(parse_arguments(args))
    def test_shared_initial_weights_and_business_heads_exactly_match_control(self):
        torch.manual_seed(17);old=self.fresh(False)
        torch.manual_seed(17);new=self.fresh()
        for name,value in old.state_dict().items():torch.testing.assert_close(value,new.state_dict()[name],atol=0,rtol=0)
        self.assertEqual(sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters()),39512)
        for name in ('choice_head','quantity_head','position_head'):self.assertIs(type(getattr(new,name)),type(getattr(old,name)))
    def test_all_five_roles_are_used_and_receive_gradients(self):
        enc=self.fresh().backbone.shared_encoder
        base=dict(name='hp',branch='dynamic',status='known',value_type='number',value=1.)
        variants=[base]+[dict(base,**{key:value}) for key,value in [('name','Damage'),('branch','configuration'),('status','unknown'),('value_type','boolean'),('value',2.)]]
        values=enc(variants)
        for i in range(1,len(values)):self.assertGreater((values[0]-values[i]).abs().max().item(),1e-6)
        (values[:,0]*torch.arange(1,len(values)+1)).sum().backward()
        for projection in enc.record_projections:self.assertGreater(projection.weight.grad.abs().max().item(),0)
        self.assertGreater(enc.record_network[0].weight.grad.abs().max().item(),0)
        self.assertGreater(enc.known_symbols.weight.grad.abs().max().item(),0)
    def test_unknown_fields_nested_values_arrays_and_generic_objects_remain_distinct(self):
        enc=self.fresh().backbone.shared_encoder
        base=dict(name='未来字段',branch='future_branch',status='known',value_type='future_nested',value={'x':[1,2,3],'unknown':True})
        changed=deepcopy(base);changed['value']['x']=[3,2,1]
        renamed=dict(base,name='另一个未来字段');ordinary={**base,'extra_metadata':'retained'}
        x=enc([base,changed,renamed,ordinary,{},[],None])
        self.assertTrue(torch.isfinite(x).all())
        for i in range(1,len(x)):self.assertGreater((x[0]-x[i]).abs().max().item(),1e-6)
        self.assertEqual(expand_objects(compact_objects([base,changed,renamed,ordinary])),[base,changed,renamed,ordinary])
    def test_full_typed_transport_and_nested_recall_share_one_field_record(self):
        enc=self.fresh().backbone.shared_encoder;self.assertIsInstance(enc,AttributeRecordEncoder)
        o=fixture();barb=deepcopy(o['typed_entities']['entities'][0]);hero=deepcopy(barb);hero.update(type_id=28000000)
        from coc_battle.entity_schema import type_vocabulary
        hero['type_index']=type_vocabulary()[28000000]
        spell=deepcopy(o['typed_entities']['resources'][0]);spell['configuration']=[hero,hero]
        roots=[barb,spell];converted=typed_json(roots,owner=enc);hp=next(a for a in converted[0]['attributes'].members if a['name']=='hp')
        packed=enc.pack(converted+[hp]);target=packed['indices'][-1]
        occurrences=sum(int(np.sum(s['children']==target)) for s in packed['schedule']);self.assertGreaterEqual(occurrences,2)
        encoded_count=sum(int(np.sum(s['node_ids'][s['record_rows']]==target)) for s in packed['schedule'] if 'record_rows' in s);self.assertEqual(encoded_count,1)
        self.assertEqual(expand_objects(compact_objects(converted)),converted)
        numeric=prepare(dict(o,typed_entities=dict(o['typed_entities'],entities=roots)),{})['typed_entities']['entities']
        self.assertEqual(typed_json(numeric,owner=enc),converted)
    def test_status_records_not_applicable_unknown_and_missing_are_preserved(self):
        enc=self.fresh().backbone.shared_encoder;n=deepcopy(fixture()['typed_entities']['entities'][0]);n['attributes'].append(attr('ability_ready',None,status='not_applicable'))
        other=deepcopy(n);other['attributes'][-1]=attr('ability_ready',None,status='unknown')
        missing=deepcopy(n);missing['attributes'].pop()
        converted=typed_json([n,other,missing],owner=enc);self.assertEqual(len(converted[0]['attributes'].members),len(n['attributes']))
        x=enc(converted)
        self.assertGreater((x[0]-x[1]).abs().max().item(),1e-6);self.assertGreater((x[0]-x[2]).abs().max().item(),1e-6)
    def test_uniform_heads_masks_wait_empty_records_replay_and_manifest_restore(self):
        m=self.fresh();draft=two_choices('draft');battle=two_choices('battle');wait=fixture();wait['legal_actions']=[leaf('wait',maximum=8,quantity=True)]
        observations=[draft,battle,wait]
        with torch.no_grad():pred=m.parallel_predictions(observations)
        torch.testing.assert_close(pred['choice'][:2].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
        samples=[m.act_batch([o],greedy=True)[0] for o in observations];lp=m.evaluate_batch(observations,[s[0] for s in samples])[0]
        torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6)
        manifest=m.checkpoint_manifest();restored=policy_from_manifest(manifest);restored.load_state_dict(m.state_dict(),strict=True);self.assertEqual(manifest,restored.checkpoint_manifest())
        self.assertEqual(manifest['attribute_record_channels'],dict(name=32,branch=8,status=8,value_type=8,value=32))
        self.assertNotIn('attribute_record_mlp',self.fresh(False).checkpoint_manifest()['architecture'])
