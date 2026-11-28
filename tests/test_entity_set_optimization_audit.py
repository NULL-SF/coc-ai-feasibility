"""Numerical and lifetime checks for the optimized entity input pipeline."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
import torch
from test_attack_configuration_input import fixture,observe
from coc_battle.entity_draft_observation import current_battle_observation
from training.entity_set_policy import EntitySetPolicy
from training.observation_transport import inference_observation,prepare_entity_set_draft
from training.typed_entity_tensorizer import replay_payload
from training.multigpu_grpo import MultiGPUGroupLearner

class OptimizationAudit(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(119)
        scenario,profile=fixture()
        self.raw=observe(dict(scenario,policy_input_encoding='typed-entities-v1'),profile)
        self.raw['typed_entities']=current_battle_observation(self.raw['typed_entities'])
        self.model=EntitySetPolicy(native_positions=False,layers=1,query_chunk=128)
        self.packed=inference_observation(self.raw)
        self.packed=dict(self.packed,typed_entities=replay_payload(self.packed['typed_entities']))

    def test_full_cached_replay_matches_raw_four_adam_updates(self):
        raw=deepcopy(self.model)
        object.__setattr__(raw.combat,'backbone',raw.backbone)
        raw.backbone.optimize_inputs=False
        action=raw.combat.act(self.raw)[0]
        optimizers=[torch.optim.Adam(m.parameters(),lr=2e-5) for m in (raw,self.model)]
        self.model.backbone.begin_training_inputs()
        try:
            for _ in range(4):
                outputs=[]
                for model,obs,opt in zip((raw,self.model),(self.raw,self.packed),optimizers):
                    opt.zero_grad(set_to_none=True)
                    lp,_,ent=model.combat.evaluate_batch([obs],[action]);outputs.append((lp,ent))
                    (-.73*lp.mean()-.003*ent.mean()).backward()
                for a,b in zip(outputs[0],outputs[1]):torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
                for a,b in zip(raw.parameters(),self.model.parameters()):
                    self.assertEqual(a.grad is None,b.grad is None)
                    if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=3e-5)
                for model,opt in zip((raw,self.model),optimizers):
                    torch.nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
                for a,b in zip(raw.parameters(),self.model.parameters()):torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-5)
                for _,tensor in self.model.backbone.typed_encoder._training_inputs['tensors'].values():
                    self.assertFalse(tensor.requires_grad);self.assertIsNone(tensor.grad_fn)
                for _,prepared in self.model.backbone._input_cache.values():
                    for tensor in prepared[-1].values():
                        self.assertFalse(tensor.requires_grad);self.assertIsNone(tensor.grad_fn)
            for a,b in zip(optimizers[0].state.values(),optimizers[1].state.values()):
                for key in ('step','exp_avg','exp_avg_sq'):torch.testing.assert_close(a[key],b[key],atol=3e-6,rtol=3e-5)
        finally:stats=self.model.backbone.end_training_inputs()
        self.assertEqual(stats['misses'],1);self.assertEqual(stats['hits'],3)
        self.assertIsNone(self.model.backbone._action_cache)
        self.assertIsNone(self.model.backbone._input_cache)
        self.assertIsNone(self.model.backbone.typed_encoder._training_inputs)

    def test_bulk_parameter_copy_invalidates_inference_embeddings(self):
        encoder=self.model.backbone.typed_encoder
        payload=self.packed['typed_entities']
        roots=payload['entities']+payload['resources']+[payload['context']]+payload['operations']
        with torch.no_grad():
            before=encoder(roots).clone();signature=encoder._cache_signature
            parameters=list(encoder.parameters());versions=[p._version for p in parameters]
            torch._foreach_copy_(parameters,[p+.02 for p in parameters])
            self.assertTrue(all(p._version>v for p,v in zip(parameters,versions)))
            cached=encoder(roots)
            self.assertNotEqual(signature,encoder._cache_signature)
        fresh=encoder(roots)
        torch.testing.assert_close(cached,fresh,atol=2e-5,rtol=2e-5)
        self.assertGreater(float((before-cached).abs().max()),1e-5)

    def test_cached_spatial_offsets_and_wait_match_raw_replay(self):
        import numpy as np
        model=EntitySetPolicy(native_positions=True,layers=1,query_chunk=2048)
        raw=deepcopy(model);object.__setattr__(raw.combat,'backbone',raw.backbone)
        raw.backbone.optimize_inputs=False
        ri=next(i for i,r in enumerate(self.raw['resources']) if r['spatial'] and r['count_mask'][0])
        cell=int(np.flatnonzero(self.raw['resources'][ri]['position_mask'])[0])
        wait=next(i for i,r in enumerate(self.raw['resources']) if r['kind']=='wait')
        actions=[dict(resource=ri,count_index=0,cell=cell,offset_x=17,offset_y=239),dict(resource=wait,count_index=0)]
        model.backbone.begin_training_inputs()
        try:
            for _ in range(2):
                outputs=[]
                for m,obs in ((raw,self.raw),(model,self.packed)):
                    m.zero_grad(set_to_none=True)
                    lp,_,ent=m.combat.evaluate_batch([obs,obs],actions)
                    (-lp.mean()-.003*ent.mean()).backward();outputs.append((lp,ent))
                for a,b in zip(*outputs):torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
                self.assertGreater(float(model.combat.offset_x.weight.grad.abs().sum()),0.)
                for a,b in zip(raw.parameters(),model.parameters()):
                    self.assertEqual(a.grad is None,b.grad is None)
                    if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=3e-5)
                    with torch.no_grad():a.add_(.00001);b.add_(.00001)
        finally:model.backbone.end_training_inputs()

    def test_training_input_cache_released_on_update_exception(self):
        learner=object.__new__(MultiGPUGroupLearner)
        learner.replicas=[SimpleNamespace(backbone=self.model.backbone)]
        def fail(_):
            self.assertIsNotNone(self.model.backbone._input_cache)
            raise RuntimeError('injected update failure')
        learner._update=fail
        with self.assertRaisesRegex(RuntimeError,'injected update failure'):learner.update([])
        self.assertIsNone(self.model.backbone._input_cache)
        self.assertIsNone(self.model.backbone._action_cache)
        self.assertIsNone(self.model.backbone.typed_encoder._training_inputs)
