"""Complete relation partitions and one shared field/group/object network."""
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
from training.semantic_object_encoder import RelationObjectEncoder,compact_objects,expand_objects
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices


class RelationObjectPoolingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def fresh(self,enabled=True):
        args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual','--attribute-record-mlp']
        return build_model(parse_arguments(args+(['--relation-object-pooling'] if enabled else [])))

    def nested(self):
        hero=deepcopy(fixture()['typed_entities']['entities'][0])
        future=dict(key='future_field',key_id=10000,branch='future_branch',status='known',value_type='future_nested',value={'payload':[1,2,3]},raw_value={'payload':[1,2,3]})
        return node(26000017,'resource',attributes=[attr('hp',100,branch='static'),attr('max_hp',200,branch='configuration'),attr('ability_ready',None,status='not_applicable'),future],children=[hero,hero])

    def test_complete_edge_partition_including_unknown_branch_and_duplicate_children(self):
        enc=self.fresh().backbone.shared_encoder;roots=typed_json([self.nested()],owner=enc)
        self.assertEqual(expand_objects(compact_objects(roots)),roots)
        packed=enc.pack(roots);found=False
        for step in packed['schedule']:
            if 'relation_rows' not in step:continue
            rows=step['relation_rows'];np.testing.assert_array_equal(rows,np.flatnonzero(step['node_kinds']==7))
            offsets=np.r_[0,np.cumsum(step['sizes'])]
            expected=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in rows])
            np.testing.assert_array_equal(np.sort(step['relation_edges']),expected)
            self.assertEqual(len(np.unique(step['relation_edges'])),len(expected))
            self.assertEqual(sum(step['relation_lengths']),len(expected))
            for j,row in enumerate(rows):
                if step['node_ids'][row]==packed['indices'][0]:
                    np.testing.assert_array_equal(step['relation_lengths'].reshape(-1,6)[j],[1,1,1,1,2,5]);found=True
        self.assertTrue(found)

    def test_common_initial_parameters_and_heads_unchanged(self):
        torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh()
        for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
        self.assertEqual(sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters()),131968)
        self.assertIsInstance(b.backbone.shared_encoder,RelationObjectEncoder)
        for name in ('choice_head','quantity_head','position_head'):self.assertIs(type(getattr(a,name)),type(getattr(b,name)))
        self.assertEqual(len(b.backbone.encoder.layers),3)

    def test_pure_generic_json_and_field_records_keep_exact_previous_encoder(self):
        torch.manual_seed(17);a=self.fresh(False);torch.manual_seed(17);b=self.fresh()
        roots=[{'arbitrary':['未知',True,{'ordered':[2,1]}]},dict(name='future',branch='future',status='known',value_type='number',value=3),{},[],None]
        with torch.no_grad():x=a.backbone.shared_encoder(roots);y=b.backbone.shared_encoder(roots)
        torch.testing.assert_close(x,y,atol=0,rtol=0)

    def test_record_only_fast_path_keeps_outputs_and_used_gradients(self):
        torch.manual_seed(17);a=self.fresh(False).backbone.shared_encoder
        torch.manual_seed(17);b=self.fresh().backbone.shared_encoder
        records=[dict(name='hp',branch='dynamic',status='known',value_type='number',value=v) for v in (1,2,3)]
        x=a(records);y=b(records);torch.testing.assert_close(x,y,atol=0,rtol=0)
        x[:,0].sum().backward();y[:,0].sum().backward()
        for name,p in a.named_parameters():
            q=dict(b.named_parameters())[name]
            if p.grad is not None and p.grad.abs().max()>0:
                self.assertIsNotNone(q.grad);torch.testing.assert_close(p.grad,q.grad,atol=1e-6,rtol=1e-5)

    def test_nested_order_multiplicity_and_shared_gradient_flow(self):
        enc=self.fresh().backbone.shared_encoder;a=self.nested();b=deepcopy(a)
        b['attributes'].reverse();b['configuration'].reverse()
        c=deepcopy(a);c['configuration']=c['configuration'][:1]
        x=enc.encode_typed([a,b,c]);torch.testing.assert_close(x[0],x[1],atol=3e-6,rtol=1e-5)
        self.assertGreater((x[0]-x[2]).abs().max().item(),1e-5)
        x[:,0].sum().backward()
        for p in (enc.relation_group[0].weight,enc.relation_fusion[0].weight,enc.record_network[0].weight,enc.basic_network[0].weight,enc.detail_scale):
            self.assertIsNotNone(p.grad);self.assertGreater(p.grad.abs().max().item(),0)

    def test_unknown_values_and_statuses_change_complete_features(self):
        enc=self.fresh().backbone.shared_encoder;a=self.nested();b=deepcopy(a);c=deepcopy(a)
        b['attributes'][-1]['raw_value']['payload'].reverse()
        c['attributes'][2]=attr('ability_ready',None,status='unknown')
        x=enc.encode_typed([a,b,c]);self.assertTrue(torch.isfinite(x).all())
        for j in (1,2):self.assertGreater((x[0]-x[j]).abs().max().item(),1e-5)

    def test_independent_uniform_heads_legality_and_replay(self):
        m=self.fresh();obs=[two_choices('draft'),two_choices('battle')]
        with torch.no_grad():p=m.parallel_predictions(obs)
        torch.testing.assert_close(p['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
        q=p['quantity'].softmax(-1)
        for i,n in enumerate(p['rows']['arrays']['maximum']):
            torch.testing.assert_close(q[i,:n],torch.full((n,),1/n),atol=1e-7,rtol=1e-6);self.assertTrue((q[i,n:]==0).all())
        samples=[m.act_batch([o])[0] for o in obs]
        lp=m.evaluate_batch(obs,[s[0] for s in samples])[0]
        torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6)

    def test_old_and_new_strict_manifest_restore_and_configuration(self):
        for enabled in (False,True):
            m=self.fresh(enabled);manifest=m.checkpoint_manifest()
            self.assertEqual('relation_object_pooling' in manifest['architecture'],enabled)
            restored=policy_from_manifest(manifest);restored.load_state_dict(m.state_dict(),strict=True)
            self.assertEqual(restored.checkpoint_manifest(),manifest)
        with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,relation_object_pooling=1))
        with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,frontend_mode='generic',attribute_record_mlp=False,candidate_identity_residual=False,fusion_scene_token=False))


if __name__=='__main__':unittest.main()
