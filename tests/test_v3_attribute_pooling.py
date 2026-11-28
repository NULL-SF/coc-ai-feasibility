"""Typed slots retain semantics; weighted pooling retains all fine cells."""
from copy import deepcopy
import unittest
import torch
from training.v3_set_encoder import GatedRecursiveEncoder,JsonSet,typed_json
from training.unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
from training.unified_policy import policy_from_manifest
from training.unified_transport import prepare,restore
from tests.test_v3_architecture import RecursiveEncodingTests,fixture


class TypedAttributeTests(RecursiveEncodingTests):
    def setUp(self):
        torch.manual_seed(4)
        self.encoder=GatedRecursiveEncoder(width=32,heads=4,feedforward=64,typed_attributes=True).eval()

    def test_all_slots_nested_values_unknown_text_and_gradients(self):
        base=dict(name='hp',branch='dynamic',status='known',value_type='number',value=100.)
        roots=[base]
        for key,value in [('name','max_hp'),('branch','static'),('status','unknown'),('value_type','category'),('value',99.),('name','新属性_未登记'),('value',{'英雄':{'装备':[1,2,1]}})]:
            other=dict(base);other[key]=value;roots.append(other)
        result=self.encoder(roots)
        for i in range(1,len(roots)):self.assertFalse(torch.allclose(result[0],result[i],atol=1e-6),roots[i])
        result[:,0].sum().backward()
        self.assertTrue((self.encoder.attribute_roles.grad.abs().sum(1)>0).all())
        self.assertGreater(float(self.encoder.known_symbols.weight.grad.abs().sum()),0)
        self.assertGreater(float(self.encoder.text_conv.weight.grad.abs().sum()),0)
        self.assertTrue(torch.isfinite(result).all())

    def test_typed_adapter_is_unchanged_and_key_mlp_work_is_reduced(self):
        roots=fixture()['typed_entities']['entities']
        reference=typed_json(roots)
        actual=typed_json(roots,cache=self.encoder._json,owner=self.encoder)
        self.assertEqual(reference,actual)
        ordinary=GatedRecursiveEncoder(width=32,heads=4,feedforward=64)
        a=ordinary.pack(reference);b=self.encoder.pack(actual)
        self.assertEqual(a['node_count'],b['node_count'])
        self.assertLess(sum(len(s['keyed']) for s in b['schedule']),sum(len(s['keyed']) for s in a['schedule']))
        self.assertGreater(sum(len(s['attribute_edges']) for s in b['schedule']),0)
        self.assertLess(b['text_data'].shape[0],a['text_data'].shape[0])


class WeightedRegionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(9)
        self.model=UnifiedV3Policy(UnifiedV3Config(recursive_encoder='gated',spatial_grid_size=10,attribute_encoding='typed',spatial_pooling='weighted'))

    def test_starts_at_mean_and_learns_without_dropping_cells(self):
        back=self.model.backbone;x=torch.randn(1,2500,128,requires_grad=True)
        mean=x.reshape(1,10,5,10,5,128).mean((2,4)).reshape(1,100,128)
        result=back.reduce_spatial(x);torch.testing.assert_close(result,mean)
        result.sum().backward();torch.testing.assert_close(x.grad,torch.full_like(x,.04))
        self.assertGreater(float(back.region_score.weight.grad.abs().sum()),0)
        with torch.no_grad():back.region_score.weight[0,0]=2
        actual=back.reduce_spatial(x.detach())
        self.assertFalse(torch.allclose(actual,mean))
        regions=x.detach().reshape(1,10,5,10,5,128).permute(0,1,3,2,4,5).reshape(1,100,25,128)
        w=.5*torch.softmax(back.region_score(regions).float(),2)+.5/25
        self.assertTrue((w>=.5/25).all());torch.testing.assert_close(w.sum(2),torch.ones(1,100,1))

    def test_transport_manifest_replay_and_full_gradients(self):
        m=self.model;o=fixture();o['legal_actions']=o['legal_actions'][:1]
        action,lp,_,_=m.act(o,greedy=True)
        packed=restore(prepare(o,{},wire=True),{})
        actual,_,ent=m.evaluate_batch([packed],[action])
        self.assertAlmostEqual(float(actual.detach()),lp,places=4)
        (-actual.mean()-.003*ent.mean()).backward()
        self.assertEqual(m.backbone.last_layout['spatial'],100)
        self.assertIsNotNone(m.backbone.entity_encoder.attribute_roles.grad)
        self.assertIsNotNone(m.backbone.region_score.weight.grad)
        clone=policy_from_manifest(m.checkpoint_manifest());clone.load_state_dict(m.state_dict(),strict=True)
        torch.testing.assert_close(clone.evaluate_batch([o],[action])[0],actual)
        old=UnifiedV3Policy(UnifiedV3Config(recursive_encoder='gated',spatial_grid_size=10))
        self.assertNotIn('attribute_encoding',old.checkpoint_manifest()['architecture'])
        self.assertNotIn('spatial_pooling',old.checkpoint_manifest()['architecture'])


if __name__=='__main__':unittest.main()
