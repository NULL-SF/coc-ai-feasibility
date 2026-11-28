import unittest
import torch
from test_attack_configuration_input import fixture, observe
from training.spatial_draft import DraftBuilder
from training.entity_set_policy import EntitySetPolicy
from coc_battle.entity_draft_observation import current_battle_observation

class EntitySetPolicyTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(31)
        self.scenario,self.profile=fixture()
        scenario=dict(self.scenario,policy_entity_set_draft=True)
        self.draft=DraftBuilder(scenario,self.profile).observation()
        scenario=dict(self.scenario,policy_input_encoding='typed-entities-v1')
        self.battle=observe(scenario,self.profile)
        self.battle['typed_entities']=current_battle_observation(self.battle['typed_entities'])
        self.model=EntitySetPolicy(native_positions=False,layers=1,query_chunk=128)

    def test_draft_and_combat_sample_replay_and_gradients(self):
        for head,obs in ((self.model.draft,self.draft),(self.model.combat,self.battle)):
            action,old,_,_=head.act(obs)
            lp,value,ent=head.evaluate_batch([obs],[action])
            self.assertAlmostEqual(float(lp[0].detach()),old,places=5)
            self.assertTrue(torch.isfinite(lp).all())
            (-lp.mean()).backward()
            self.assertGreater(float(head.count.weight.grad.abs().sum()),0.)
            self.model.zero_grad(set_to_none=True)

    def test_shared_encoder_receives_draft_and_combat_gradients(self):
        for head,obs in ((self.model.draft,self.draft),(self.model.combat,self.battle)):
            action,_,_,_=head.act(obs)
            lp,_,_=head.evaluate_batch([obs],[action]);(-lp.mean()).backward()
            self.assertGreater(float(self.model.backbone.typed_encoder.types.weight.grad.abs().sum()),0.)
            self.model.zero_grad(set_to_none=True)

    def test_numeric_transport_and_checkpoint_roundtrip(self):
        import io
        from training.observation_transport import inference_observation
        action,old,_,_=self.model.combat.act(self.battle)
        packed=inference_observation(self.battle)
        packed_lp,_,_=self.model.combat.evaluate_batch([packed],[action])
        self.assertAlmostEqual(float(packed_lp[0].detach()),old,places=5)
        saved=io.BytesIO();torch.save(self.model.state_dict(),saved);saved.seek(0)
        restored=EntitySetPolicy(native_positions=False,layers=1,query_chunk=128)
        restored.load_state_dict(torch.load(saved,weights_only=True))
        restored_lp,_,_=restored.combat.evaluate_batch([packed],[action])
        torch.testing.assert_close(packed_lp,restored_lp,atol=1e-6,rtol=1e-6)

    def test_batch_vs_scalar_replay(self):
        items=[self.draft,self.draft]
        actions=[self.model.draft.act(o)[0] for o in items]
        together=self.model.draft.evaluate_batch(items,actions)[0]
        separately=torch.cat([self.model.draft.evaluate_batch([o],[a])[0] for o,a in zip(items,actions)])
        torch.testing.assert_close(together,separately,atol=2e-5,rtol=2e-5)

    def test_prepared_draft_and_vectorized_inputs_match_original_logits_and_gradients(self):
        from copy import deepcopy
        from training.observation_transport import prepare_entity_set_draft
        action=self.model.draft.act(self.draft)[0]
        raw=deepcopy(self.model)
        object.__setattr__(raw.draft,'backbone',raw.backbone)
        raw.backbone.optimize_inputs=False
        prepared=prepare_entity_set_draft(self.draft,{})
        self.model.backbone.begin_training_inputs()
        try:
            for _ in range(2):
                self.model.zero_grad(set_to_none=True);raw.zero_grad(set_to_none=True)
                a=raw.draft.evaluate_batch([self.draft],[action])
                b=self.model.draft.evaluate_batch([prepared],[action])
                for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=2e-6,rtol=2e-5)
                (-a[0].mean()-.003*a[2].mean()).backward()
                (-b[0].mean()-.003*b[2].mean()).backward()
                for x,y in zip(raw.parameters(),self.model.parameters()):
                    if x.grad is not None:torch.testing.assert_close(x.grad,y.grad,atol=2e-6,rtol=2e-5)
        finally:self.model.backbone.end_training_inputs()

    def test_training_input_cache_preserves_gradients_after_parameter_updates(self):
        from copy import deepcopy
        baseline=deepcopy(self.model)
        for model in (baseline,self.model):
            object.__setattr__(model.draft,'backbone',model.backbone)
        encoder=self.model.backbone.typed_encoder
        encoder.begin_training_inputs()
        action=self.model.draft.act(self.draft)[0]
        try:
            for _ in range(4):
                for model in (baseline,self.model):
                    model.zero_grad(set_to_none=True)
                    lp,_,entropy=model.draft.evaluate_batch([self.draft],[action])
                    (-lp.mean()-.003*entropy.mean()).backward()
                for a,b in zip(baseline.parameters(),self.model.parameters()):
                    if a.grad is not None:
                        torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-5)
                        with torch.no_grad():
                            a.add_(a.grad,alpha=-1e-4);b.add_(b.grad,alpha=-1e-4)
        finally:
            stats=encoder.end_training_inputs()
        self.assertGreater(stats['hits'],0)
        self.assertIsNone(encoder._training_inputs)

    def test_native_integer_offsets_and_nonspatial_actions(self):
        import numpy as np
        from coc_battle.spatial import SpatialObserver, native_actions
        scenario=dict(self.scenario,policy_input_encoding='typed-entities-v1',
            policy_entity_set_current=True,policy_native_positions=True,policy_position_subdivisions=2)
        mask=np.zeros((100,100),dtype=bool);mask[4,3]=True
        frame=dict(step=0,destruction=0,ended=False,inventory=[])
        native=dict(observation_step=0,entities=[],deployment_mask=[1]*2500,deployment_mask_half=mask.flatten().tolist())
        obs=SpatialObserver(scenario,self.profile).build(frame,native)
        model=EntitySetPolicy(native_positions=True,layers=1,query_chunk=128)
        index=next(i for i,r in enumerate(obs['resources']) if r['kind']=='troop' and r['count_mask'][2])
        action=dict(resource=index,count_index=2,cell=403,offset_x=17,offset_y=239)
        commands=native_actions(obs,action)
        self.assertEqual(len(commands),4)
        self.assertEqual(commands[0]['x'],(3*256+17)/512)
        self.assertEqual(commands[0]['y'],(4*256+239)/512)
        lp,_,_=model.combat.evaluate_batch([obs],[action]);self.assertTrue(torch.isfinite(lp).all())
        wait=next(i for i,r in enumerate(obs['resources']) if r['kind']=='wait')
        w=dict(resource=wait,count_index=0)
        self.assertEqual(native_actions(obs,w),[])
        lp,_,_=model.combat.evaluate_batch([obs],[w]);self.assertTrue(torch.isfinite(lp).all())

    def test_operation_kind_distinguishes_shared_resource(self):
        from copy import deepcopy
        obs=deepcopy(self.battle)
        source=next(i for i,r in enumerate(obs['resources']) if r['kind']=='siege')
        action=obs['resources'][source]
        first=dict(action,kind='siege',spatial=False,count_mask=[True,False,False,False])
        second=dict(first,kind='unload')
        obs['resources']=[first,second]
        token=obs['typed_entities']['operations'][source]
        obs['typed_entities']['operations']=[token,token]
        with torch.no_grad():logits,*_=self.model.backbone.encode([obs])
        self.assertNotEqual(float(logits[0,0,-1]),float(logits[0,1,-1]))

    def test_mixed_townhall_batch_matches_scalar(self):
        import json
        from coc_battle import compile_army_plan
        from coc_battle.spatial import SpatialObserver
        from training.spatial_draft import sample_plan
        from pathlib import Path
        catalog=json.loads(Path('runs/free-army-all-townhalls-20261121/catalog.json').read_text())
        observations=[]
        for th in (1,11,18):
            item=next(i for i in catalog['eligible'] if i['split']=='train' and i['entry']['townhall']==th)
            s=dict(item['scenario'],policy_input_encoding='typed-entities-v1',policy_entity_set_draft=True,
                   policy_entity_set_current=True,policy_native_positions=True,policy_position_subdivisions=2)
            p=item['profile'];plan,_=sample_plan(self.model.draft,s,p)
            compiled=compile_army_plan(s,p,plan)
            state=dict(observation_step=0,entities=[],deployment_mask=[1]*2500,deployment_mask_half=[1]*10000)
            observations.append(SpatialObserver(compiled,p).build(dict(step=0,destruction=0,ended=False,inventory=[]),state))
        head=EntitySetPolicy(native_positions=True,layers=1,query_chunk=2048).combat
        output=head.act_batch(observations)
        actions=[v[0] for v in output]
        batched=head.evaluate_batch(observations,actions)[0]
        individual=torch.cat([head.evaluate_batch([o],[a])[0] for o,a in zip(observations,actions)])
        torch.testing.assert_close(batched,individual,atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(batched,batched.new_tensor([v[1] for v in output]),atol=2e-5,rtol=2e-5)

    def test_ignores_legacy_grid_and_rejects_old_schema(self):
        import copy
        action,_,_,_=self.model.combat.act(self.battle)
        obs=copy.copy(self.battle)
        obs['grid']=self.battle['grid']*0+12345
        actual=self.model.combat.evaluate_batch([self.battle],[action])[0]
        changed=self.model.combat.evaluate_batch([obs],[action])[0]
        torch.testing.assert_close(actual,changed,atol=0,rtol=0)
        obs['typed_entities']=dict(self.battle['typed_entities'],schema='coc-fixed-army-entities-v1')
        with self.assertRaisesRegex(ValueError,'phase/schema'):
            self.model.combat.evaluate_batch([obs],[action])

    def test_draft_world_cache_invalidates_after_weight_update(self):
        head=self.model.draft
        action,_,_,_=head.act(self.draft)
        with torch.no_grad():
            self.model.backbone.typed_encoder.types.weight.add_(.02)
            cached=head.evaluate_batch([self.draft],[action])[0]
        fresh=head.evaluate_batch([self.draft],[action])[0]
        torch.testing.assert_close(cached,fresh,atol=2e-5,rtol=2e-5)

if __name__=='__main__':unittest.main()
