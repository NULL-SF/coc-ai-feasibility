"""Semantic regressions for fixed-army typed inputs, hybrid and replay."""
from copy import deepcopy
import io
import json
import unittest
import numpy as np
import torch
from test_attack_configuration_input import fixture, observe
from coc_battle.entity_schema import attr, definition, registry_manifest, type_vocabulary
from coc_battle.entity_observation import node
from coc_battle.spatial import SpatialObserver
from training.spatial_models import SharedSpatialPolicy
from training.observation_transport import inference_observation
from training.shared_learner import SharedPPOLearner


def walk(root):
    yield root
    for c in root['configuration']:yield from walk(c)


class TypedInputTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(37)
        self.s,self.p=fixture();self.s['policy_input_encoding']='typed-entities-v1'

    def model(self,**kwargs):
        return SharedSpatialPolicy(architecture='hybrid',map_channels=8,residual_blocks=1,
                                   input_encoding='typed-entities-v1',**kwargs)

    def test_fixed_army_only_and_equipment_is_nested_not_entity(self):
        o=observe(self.s,self.p);typed=o['typed_entities']
        self.assertEqual(len(typed['entities']),len(o['entities']))
        self.assertTrue(all(r['kind']!='equipment' for r in typed['resources']))
        self.assertEqual(len(typed['resources']),len([i for i in o['items'] if i['kind'] in ('troop','spell','hero','siege') and i['selected']]))
        warden=next(r for r in typed['resources'] if r['type_id']==28000002)
        gear=[r for r in walk(warden) if r['role']=='equipment']
        self.assertEqual({r['type_id'] for r in gear},{90000004,90000005})
        self.assertTrue(any(r['role']=='MainAbilities' for r in walk(warden)))
        self.assertTrue(all(r['type_index']>0 for r in walk(warden)))
        self.assertGreater(len(type_vocabulary()),0)
        with self.assertRaises(ValueError):SpatialObserver(self.s,self.p).build(phase='draft')

    def test_hero_mode_gear_and_donation_level_reach_decoder(self):
        a=observe(self.s,self.p);s=deepcopy(self.s);s['attacker']['hero_modes']=[dict(id=28000002,cnt=1)]
        b=observe(s,self.p);m=self.model()
        ri=next(i for i,r in enumerate(a['resources']) if r['kind']=='hero' and r['type_id']==28000002)
        ea=m.backbone.encode_action_resources([a]);eb=m.backbone.encode_action_resources([b])
        self.assertGreater(float((ea[ri]-eb[ri]).detach().abs().max()),1e-7)
        self.assertEqual(next(r for r in a['typed_entities']['resources'] if r['type_id']==4000027)['configuration'][0]['attributes'][0]['raw_value'],5)
        changed=deepcopy(a)
        root=changed['typed_entities']['operations'][ri]
        gear=next(r for r in walk(root) if r['role']=='equipment')
        gear['attributes'].append(attr('DamageBoostPercent',99,branch='static'))
        ec=m.backbone.encode_action_resources([changed])
        self.assertGreater(float((ea[ri]-ec[ri]).detach().abs().max()),1e-7)

    def test_key_value_binding_unknown_zero_and_component_ownership(self):
        encoder=self.model().backbone.typed_encoder
        a=node(attributes=[attr('Damage',10),attr('AttackRange',20)])
        b=node(attributes=[attr('Damage',20),attr('AttackRange',10)])
        c=node(attributes=[attr('Damage',0)])
        d=node(attributes=[attr('Damage',None)])
        e=node(attributes=[attr('Damage',None,status='not_applicable')])
        out=encoder([a,b,c,d,e])
        for x,y in ((0,1),(2,3),(3,4)):self.assertGreater(float((out[x]-out[y]).detach().abs().max()),1e-7)
        p=node(children=[node(role='weapon_base',attributes=[attr('Damage',10)]),node(role='weapon_alt',attributes=[attr('Damage',20)])])
        q=node(children=[node(role='weapon_base',attributes=[attr('Damage',20)]),node(role='weapon_alt',attributes=[attr('Damage',10)])])
        self.assertFalse(torch.allclose(*encoder([p,q]),atol=1e-7,rtol=0))
        reordered=deepcopy(a);reordered['attributes'].reverse()
        torch.testing.assert_close(encoder([a]),encoder([reordered]),atol=2e-6,rtol=2e-6)

    def test_building_gear_is_bound_to_position_and_no_hidden_leaks(self):
        s=deepcopy(self.s)
        for i,(x,g) in enumerate(((10,0),(30,1))):
            s['layout']['buildings'].append(dict(id=500000020+i,data=1000008,lvl=14,x=x,y=15,gear=g,attack_mode=False))
        a=observe(s,self.p);s['layout']['buildings'][-1]['gear']=0;s['layout']['buildings'][-2]['gear']=1
        b=observe(s,self.p);m=self.model()
        with torch.no_grad():_,ma=m.backbone(a);_,mb=m.backbone(b)
        self.assertGreater(float((ma-mb).abs().max()),1e-7)
        # Native hidden traps are not admitted merely because they exist in memory.
        obs=SpatialObserver(s,self.p).build(dict(step=0,destruction=0,ended=False,inventory=[]),
            dict(observation_step=0,entities=[dict(id=504000001,data=12000000,kind=4,village=1,x_raw=500,y_raw=500,level=1,revealed=False)],deployment_mask=[1]*2500))
        self.assertFalse(any(r['type_id']==12000000 for r in obs['typed_entities']['entities']))

    def test_scalar_packed_batch_replay_native_offsets_and_gradients(self):
        self.s.update(policy_native_positions=True,policy_position_subdivisions=2)
        observer=SpatialObserver(self.s,self.p)
        o=observer.build(dict(step=8,destruction=0,ended=False,inventory=[]),
            dict(observation_step=8,entities=[],deployment_mask=[1]*2500,deployment_mask_half=[1]*10000))
        m=self.model(native_positions=True);packed=inference_observation(o)
        a,lp,_,_=m.combat.act(o,greedy=True)
        replay=m.combat.evaluate(packed,a)[0]
        self.assertAlmostEqual(lp,replay.item(),places=4)
        fused,maps=m.backbone.forward_batch([o,packed]);hidden=m.combat.memory(fused,torch.zeros_like(fused))
        batched,_,_=m.combat.evaluate_encoded_batch([o,packed],[a,a],hidden,maps)
        torch.testing.assert_close(batched,replay.expand(2),atol=3e-5,rtol=3e-5)
        (-batched.sum()).backward()
        enc=m.backbone.typed_encoder
        for p in (enc.keys.weight,enc.types.weight,enc.attribute[0].weight,enc.child_encoder[0].weight,m.combat.resource_encoder[0].weight):
            self.assertIsNotNone(p.grad);self.assertGreater(p.grad.abs().sum().item(),0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))

    def test_snapshot_json_is_lossless_and_version_mismatch_fails(self):
        o=observe(self.s,self.p);t=o['typed_entities']
        self.assertEqual(json.loads(json.dumps(t)),t)
        m=self.model();bad=deepcopy(o);bad['typed_entities']['registry_hash']='bad'
        with self.assertRaises(ValueError):m.backbone(bad)
        with self.assertRaises(ValueError):SharedSpatialPolicy().backbone(o)
        state=m.state_dict();state['backbone.typed_encoder.registry_digest']=torch.zeros(32,dtype=torch.uint8)
        with self.assertRaises(RuntimeError):self.model().load_state_dict(state)

    def test_context_feedback_failures_and_precision_are_preserved(self):
        self.s.update(policy_native_positions=True,policy_position_subdivisions=2)
        observer=SpatialObserver(self.s,self.p)
        observer.record([dict(kind='spell',result=1),dict(kind='spell',result=0)],
            dict(kind='spell',resource=0,count_index=0,cell=123,offset_x=255,offset_y=1))
        o=observer.build(dict(step=8,destruction=0,ended=False,inventory=[]),
            dict(observation_step=8,entities=[],deployment_mask=[1]*2500,deployment_mask_half=[1]*10000),previous_ticks=8)
        attrs={a['key']:a['raw_value'] for a in o['typed_entities']['context']['attributes']}
        self.assertEqual(attrs['previous_rejected_count'],1)
        self.assertEqual(attrs['previous_success_count'],1)
        self.assertAlmostEqual(attrs['previous_x'],(23+255/256)/100)

    def test_same_spell_different_sources_and_levels_and_loadout_survives_deployment(self):
        from pathlib import Path
        from coc_battle.army_plan import compile_army_plan
        base=Path(__file__).resolve().parents[1]/'runs/attack-model-research-20261119-max/fixed-army-anchors/next-training-super-archer-blimp'
        cfg=json.loads((base/'config.json').read_text())
        s=compile_army_plan(self.s,cfg['fixed_attack']['profile'],cfg['fixed_attack']['plan'])
        s['policy_input_encoding']='typed-entities-v1';observer=SpatialObserver(s,cfg['fixed_attack']['profile'])
        o=observer.build(dict(step=0,destruction=0,ended=False,inventory=[]),dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
        spells=[r for r in o['typed_entities']['resources'] if r['type_id']==26000035]
        self.assertEqual(len(spells),2)
        values=[{a['key']:a['raw_value'] for a in r['attributes']} for r in spells]
        self.assertEqual({(v['source'],v['level'],v['initial_count']) for v in values},
                         {('source:army',2,3),('source:donated',4,2)})
        native=dict(observation_step=8,entities=[dict(id=1,data=28000002,kind=1,village=0,team=0,
            x_raw=10*512,y_raw=11*512,level=20,hp_raw=100,max_hp_raw=100,
            ability_ready=True,ability_may_become_ready=True,ability_used=False)],deployment_mask=[1]*2500)
        live=observer.build(dict(step=8,destruction=0,ended=False,inventory=[]),native)
        hero=next(r for r in live['typed_entities']['entities'] if r['type_id']==28000002)
        self.assertEqual({r['type_id'] for r in walk(hero) if r['role']=='equipment'},{90000004,90000005})
        self.assertTrue(any(a['key']=='hero_mode' and a['raw_value']==1 for r in walk(hero) for a in r['attributes']))

    def test_vector_order_and_immutable_definition_cache(self):
        encoder=self.model().backbone.typed_encoder
        a=node(attributes=[attr('SpawnDuration',[100,500])]);b=node(attributes=[attr('SpawnDuration',[500,100])])
        self.assertGreater((encoder([a])-encoder([b])).detach().abs().max().item(),1e-7)
        first=json.dumps(observe(self.s,self.p)['typed_entities'],sort_keys=True)
        changed=deepcopy(self.s);changed['attacker']['hero_modes']=[dict(id=28000002,cnt=1)]
        observe(changed,self.p)
        self.assertEqual(first,json.dumps(observe(self.s,self.p)['typed_entities'],sort_keys=True))

    def test_previous_control_preserves_selected_resource_identity(self):
        observer=SpatialObserver(self.s,self.p)
        frame=dict(step=0,destruction=0,ended=False,inventory=[])
        native=dict(observation_step=0,entities=[],deployment_mask=[1]*2500)
        o=observer.build(frame,native)
        ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='spell' and r['type_id']==26000002)
        observer.record([dict(kind='spell',data=26000002,result=0)],dict(kind='spell',resource=ri,count_index=0,cell=100))
        after=observer.build(dict(frame,step=8),dict(native,observation_step=8),previous_ticks=8)
        previous=[r for r in after['typed_entities']['context']['configuration'] if r['kind']=='context']
        self.assertEqual(len(previous),1);self.assertEqual(previous[0]['type_id'],26000002)
        self.assertEqual(next(a['raw_value'] for a in previous[0]['attributes'] if a['key']=='source'),'source:army')

    def test_unknown_effect_level_keeps_only_level_invariant_properties(self):
        d=definition('spells',26000035,None)
        attrs={a['key']:a for a in d['attributes']}
        self.assertEqual(attrs['level']['status'],'unknown')
        self.assertEqual(attrs['Radius']['status'],'known');self.assertEqual(attrs['Radius']['raw_value'],400)
        self.assertEqual(attrs['NumberOfHits']['status'],'unknown')

    def test_empty_entities_and_mask_is_not_a_learned_state_feature(self):
        o=observe(self.s,self.p);o['entities']=[];o['typed_entities']['entities']=[]
        m=self.model();a=deepcopy(o);a['resources'][0]['count_mask']=[True,True,False,False]
        with torch.no_grad():x=m.backbone(o)[0];y=m.backbone(a)[0]
        torch.testing.assert_close(x,y,atol=0,rtol=0)
        self.assertTrue(torch.isfinite(x).all())

    def test_grpo_update_checkpoint_reload_continue(self):
        o=observe(self.s,self.p);m=self.model();learner=SharedPPOLearner(m,advantage_method='grpo',epochs=1,target_kl=None)
        episodes=[]
        for reward in (0.,1.):
            a,lp,v,_=m.combat.act(o)
            step=dict(observation=o,action=a,log_prob=lp,value=v,ticks=8,reward=reward,terminated=True)
            episodes.append(dict(version=0,draft=[],combat=[step],group='one',group_advantage=2*reward-1))
        before=m.backbone.typed_encoder.keys.weight.detach().clone()
        result=learner.update(episodes)
        self.assertGreater((before-m.backbone.typed_encoder.keys.weight).abs().sum().item(),0)
        buffer=io.BytesIO();torch.save(dict(model=m.state_dict(),optimizer=learner.optimizer.state_dict()),buffer);buffer.seek(0)
        state=torch.load(buffer,weights_only=False);loaded=self.model();loaded.load_state_dict(state['model'])
        next_learner=SharedPPOLearner(loaded,advantage_method='grpo');next_learner.optimizer.load_state_dict(state['optimizer'])
        with torch.no_grad():torch.testing.assert_close(m.backbone(o)[0],loaded.backbone(o)[0],atol=0,rtol=0)


if __name__=='__main__':unittest.main()
