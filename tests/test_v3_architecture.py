"""Network-v3 contracts: recursive sets, spatial association, native legality,
transport, replay likelihood and actual optimizer/checkpoint ownership.
"""
from copy import deepcopy
import tempfile
import unittest
import numpy as np
import torch
from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr
from coc_battle.unified_actions import token,leaf,resolve,command,PROTOCOL
from coc_battle.v3_positions import ENCODING,LEGACY,tile_mask,offset_masks,raw_coordinates,legal
from coc_battle.unified_draft import UnifiedDraft
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from training.v3_set_encoder import RecursiveSetEncoder,JsonSet,SetTransformer,typed_json
from training.unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
from training.unified_transport import prepare,restore


def fixture():
    scenario,_=make_task();o=UnifiedDraft(scenario,permanent_attack_profile(1)).observation()
    a=node(4000000,'unit',attributes=[attr('x',.021,normalized=True),attr('y',.041,normalized=True),attr('hp',100)])
    b=node(4000001,'unit',attributes=[attr('x',.024,normalized=True),attr('y',.047,normalized=True)])
    r=node(4000000,'resource',attributes=[attr('remaining_count',3)])
    o=dict(o,phase='battle',command_budget=3,context=dict(clock=8,remaining_seconds=180))
    p=dict(o['typed_entities'],entities=[a,b],resources=[r]);o['typed_entities']=p
    mask=np.zeros((100,100),bool);mask[5,2]=True
    o['legal_actions']=[leaf('deploy_troop',[token('source','army'),token('resource',4000000,r)],maximum=3,quantity=True,spatial=True,position_mask=mask,data=4000000)]
    o['legal_actions'].append(leaf('wait',maximum=8,quantity=True))
    return o


class RecursiveEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):torch.manual_seed(4);self.encoder=RecursiveSetEncoder(width=32,heads=4,feedforward=64).eval()
    def test_nested_variable_fields_types_order_and_gradients(self):
        x={'type':'giant','level':10,'hp':999,'pet':{'type':'unicorn','level':10}}
        y={'hp':999,'level':10,'pet':{'level':10,'type':'unicorn'},'type':'giant'}
        a,b=self.encoder([x,y]);torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6)
        changed=[{'type':'giant','level':10},{'type':'giant','level':10,'hp':998},
                 {'hp':10},{'level':10},{'hp':'10'},{'hp':None},{},[],False,0]
        out=self.encoder(changed);self.assertEqual(out.shape,(10,32));self.assertTrue(torch.isfinite(out).all())
        for i in range(len(out)):
            for j in range(i):self.assertFalse(torch.allclose(out[i],out[j],atol=1e-6))
        loss=out[:,0].sum();loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in self.encoder.parameters() if p.grad is not None),0)
    def test_set_permutation_multiplicity_and_array_order(self):
        x={'type':'barbarian','hp':15};y={'type':'queen','hp':300}
        a,b,c,d,e=self.encoder([JsonSet((x,y)),JsonSet((y,x)),JsonSet((x,x,y)),[x,y],[y,x]])
        torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6)
        self.assertFalse(torch.allclose(a,c));self.assertFalse(torch.allclose(d,e))
    def test_limits_cycle_and_new_field(self):
        out=self.encoder([{'unseen_field_新字段':{'anything':42}}]);self.assertEqual(out.shape,(1,32))
        cyclic={};cyclic['self']=cyclic
        with self.assertRaises(ValueError):self.encoder([cyclic])
        with self.assertRaises(ValueError):self.encoder([{'x':float('nan')}])
        with self.assertRaises(TypeError):self.encoder([{1:'bad key'}])
        self.assertTrue(torch.isfinite(self.encoder([{'large':1e300}])).all())
    def test_padding_does_not_change_string_or_root_encoding(self):
        with torch.no_grad():
            a=self.encoder.strings(['hp'])[0];b=self.encoder.strings(['hp','very_long_unknown_field_name'])[0]
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
            x={'hp':15};a=self.encoder([x])[0];b=self.encoder([x,{'some_other_key':list(range(10))}])[0]
            torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-6)

    def test_shared_subtree_cannot_bypass_depth_limit(self):
        self.encoder.max_depth=3
        shared={'leaf':1}
        # First visit caches the subtree at a shallow depth; the later alias
        # must still account for all descendants at its new location.
        self.encoder.pack([shared,{'a':{'b':shared}}])
        with self.assertRaisesRegex(ValueError,'nesting'):
            self.encoder.pack([shared,{'a':{'b':{'c':shared}}}])
        with self.assertRaisesRegex(ValueError,'nesting'):
            self.encoder.pack([{'a':{'b':{'c':{'leaf':1}}}}])


class V3PositionTests(unittest.TestCase):
    def test_spatial_bucket_boundary_recovers_native_integer_lattice(self):
        from training.v3_backbone import coordinates
        for raw in range(25600):
            value=raw/512
            obj={'attributes':[dict(key=k,value=value/50,status='known') for k in ('x','y')]}
            self.assertEqual(coordinates(obj),(value,value))

    def test_all_quadrant_patterns_and_offset_prefixes(self):
        for bits in range(16):
            q=np.asarray([(bits>>i)&1 for i in range(4)],bool).reshape(2,2)
            mask=np.zeros((100,100),bool);mask[98:100,98:100]=q
            self.assertEqual(bool(tile_mask(mask)[49,49]),bool(bits))
            xm=offset_masks(mask,2499)
            for dx in (0,255,256,511):
                ym=offset_masks(mask,2499,dx)
                self.assertEqual(bool(xm[dx]),bool(q[:,dx//256].any()))
                for dy in (0,255,256,511):
                    p=dict(cell=2499,offset_x=dx,offset_y=dy)
                    self.assertEqual(bool(ym[dy]),bool(q[dy//256,dx//256]))
                    self.assertEqual(legal(mask,p,ENCODING),bool(q[dy//256,dx//256]))
    def test_full_axis_coverage_and_legacy_equivalence(self):
        for raw in range(25600):
            cell,offset=divmod(raw,512)
            x,y=raw_coordinates(dict(cell=cell,offset_x=offset,offset_y=0),ENCODING)
            self.assertEqual((x,y),(raw,0))
        rng=np.random.default_rng(3);mask=rng.integers(0,2,(100,100)).astype(bool)
        for _ in range(1000):
            x,y=rng.integers(0,25600,2).tolist()
            new=dict(cell=(y//512)*50+x//512,offset_x=x%512,offset_y=y%512)
            old=dict(cell=(y//256)*100+x//256,offset_x=x%256,offset_y=y%256)
            self.assertEqual(raw_coordinates(new,ENCODING),raw_coordinates(old,LEGACY))
            self.assertEqual(legal(mask,new,ENCODING),legal(mask,old,LEGACY))


class V3PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);torch.manual_seed(42)
        cls.model=UnifiedV3Policy(UnifiedV3Config(encoder_layers=1,decoder_layers=1))
    def test_real_actor_transport_replay_and_three_head_gradients(self):
        m=self.model;m.zero_grad(set_to_none=True);o=fixture()
        # Sample the deployment distribution with competing quantity/resource
        # decisions; wait remains a legal competing choice for gradient checks.
        a,lp,_,_=m.act(o,generator=torch.Generator().manual_seed(9))
        if a['choices'][0]['value']=='wait':
            a=dict(protocol=PROTOCOL,position_encoding=ENCODING,choices=[dict(field=t['field'],value=t['value']) for t in o['legal_actions'][0]['choices']],quantity=2,position=dict(cell=101,offset_x=12,offset_y=300),field_active=o['legal_actions'][0]['field_active'])
            lp=float(m.evaluate_batch([o],[a])[0].detach())
        self.assertEqual(a['position_encoding'],ENCODING);resolve(o,a)
        x,y=command(o,a)[0]['x'],command(o,a)[0]['y']
        self.assertTrue(1<=x<1.5 and 2.5<=y<3)
        packed=restore(prepare(o,{},wire=True),{})
        actual,_,entropy=m.evaluate_batch([packed],[a])
        self.assertAlmostEqual(lp,float(actual.detach()),places=4)
        self.assertTrue(torch.isfinite(entropy).all());(-actual.sum()).backward()
        for module in (m.backbone.entity_encoder,m.backbone.spatial_encoder,m.backbone.resource_encoder,m.backbone.global_encoder,
                       m.choice_head,m.quantity_head,m.position_head):
            grad=sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)
            self.assertGreater(grad,0,type(module).__name__)
        self.assertEqual(m.backbone.last_layout,dict(spatial=2500,entities=2,resources=1,global_tokens=1))
    def test_entity_permutation_is_equivariant_and_region_counts_survive(self):
        o=fixture();r=deepcopy(o);r['typed_entities']['entities'].reverse()
        with torch.no_grad():
            a=self.model.backbone(o);b=self.model.backbone(r)
        torch.testing.assert_close(a[:,:2500],b[:,:2500],atol=3e-5,rtol=3e-5)
        torch.testing.assert_close(a[:,2500:2502],b[:,2500:2502].flip(1),atol=3e-5,rtol=3e-5)
        torch.testing.assert_close(a[:,2502:],b[:,2502:],atol=3e-5,rtol=3e-5)
    def test_checkpoint_manifest_and_parameters_are_independent(self):
        m=self.model
        groups=[m.backbone.entity_encoder,m.backbone.resource_encoder,m.backbone.global_encoder,m.backbone.spatial_encoder]
        ids=[{id(p) for p in g.parameters()} for g in groups]
        for i in range(len(ids)):
            for j in range(i):self.assertFalse(ids[i]&ids[j])
        self.assertEqual(m.checkpoint_manifest()['network_version'],'set-spatial-v3')
        from training.unified_learner import UnifiedGRPOLearner
        learner=UnifiedGRPOLearner(m,window=1,epochs=1)
        with tempfile.TemporaryDirectory() as path:
            learner.save(path+'/v3.pt');learner.load(path+'/v3.pt')
            from training.unified_policy import UnifiedAttackPolicy
            with self.assertRaises(ValueError):UnifiedGRPOLearner(UnifiedAttackPolicy()).load(path+'/v3.pt')
            from training.unified_policy import policy_from_manifest
            restored=policy_from_manifest(m.checkpoint_manifest())
            restored.load_state_dict(m.state_dict(),strict=True)
    def test_illegal_subtile_rejected_and_dummy_position_ignored(self):
        o=fixture();o['legal_actions']=o['legal_actions'][:1];a,_,_,_=self.model.act(o)
        bad=deepcopy(a);bad['position']['offset_y']=0
        with self.assertRaises(ValueError):resolve(o,bad)
        # Explicit encoding prevents same-looking tile IDs being replayed as legacy.
        bad=deepcopy(a);del bad['position_encoding']
        with self.assertRaises(ValueError):self.model.evaluate_batch([o],[bad])
        from training.unified_policy import UnifiedAttackPolicy
        with self.assertRaises(ValueError):UnifiedAttackPolicy().evaluate_batch([o],[a])

    def test_raw_values_nested_recall_and_reference_identity(self):
        member=node(4000000,'unit',attributes=[attr('hp',999),attr('level',10)])
        group=node(kind='resource',attributes=[attr('remaining_count',2)],children=[member,member])
        raw=typed_json([group])[0]
        encoded_member=raw['configuration'].members[0]
        hp=next(a for a in encoded_member['attributes'].members if a['name']=='hp')
        self.assertEqual(hp['value'],999)
        self.assertEqual(encoded_member['type'],'catalog:4000000')
        with torch.no_grad():
            a=self.model.token_embeddings([token('group',0,group)])
            b=self.model.token_embeddings([token('group',99,group)])
            changed=deepcopy(group);changed['configuration'].pop()
            c=self.model.token_embeddings([token('group',0,changed)])
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        self.assertFalse(torch.allclose(a,c,atol=1e-6))

if __name__=='__main__':unittest.main()
