"""v2 optimization contracts adapted to v3: true batches, safe caches, RNG,
probabilities/gradients and replicated optimizer semantics."""
from copy import deepcopy
import unittest
from unittest.mock import patch
import torch
from coc_battle.unified_draft import UnifiedDraft
from coc_battle.unified_actions import leaf
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from training.unified_transport import prepare,restore
from training.unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
from training.unified_learner import UnifiedGRPOLearner
from tests.test_v3_architecture import fixture


class V3EfficiencyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(15)
        self.model=UnifiedV3Policy(UnifiedV3Config(encoder_layers=1,decoder_layers=1))
    def observations(self):
        scenario,_=make_task()
        draft=UnifiedDraft(scenario,permanent_attack_profile(1)).observation()
        battle=fixture()
        empty=deepcopy(battle);empty['typed_entities']['entities']=[];empty['typed_entities']['resources']=[]
        empty['legal_actions']=[leaf('wait',maximum=5,quantity=True)]
        return [restore(prepare(o,{},wire=True),{}) for o in (draft,battle,empty)]
    def test_real_batch_scalar_probabilities_and_gradients(self):
        obs=self.observations();reference=deepcopy(self.model)
        actions=[reference._single(o,greedy=True)[0] for o in obs]
        scalar=torch.stack([reference._single(o,a)[1] for o,a in zip(obs,actions)])
        batches=[]
        hook=self.model.backbone.encoder.register_forward_pre_hook(lambda m,args:batches.append(args[0].shape[0]))
        actual=self.model.evaluate_batch(obs,actions)[0];hook.remove()
        self.assertEqual(batches,[3])
        torch.testing.assert_close(actual,scalar,atol=3e-5,rtol=3e-5)
        (-scalar.sum()).backward();(-actual.sum()).backward()
        for (name,p),q in zip(reference.named_parameters(),self.model.parameters()):
            if p.grad is not None:
                self.assertIsNotNone(q.grad,name)
                torch.testing.assert_close(p.grad,q.grad,atol=1e-4,rtol=1e-3,msg=name)
    def test_independent_rng_padding_and_transport(self):
        obs=self.observations()
        one=[self.model._single(o,generator=torch.Generator().manual_seed(41+i))[0] for i,o in enumerate(obs)]
        many=self.model.act_batch(obs,generators=[torch.Generator().manual_seed(41+i) for i in range(len(obs))])
        self.assertEqual(one,[r[0] for r in many])
        # Batch limits change only grouping, not the episode's random stream.
        self.model.batch_limit=2
        split=self.model.act_batch(obs,generators=[torch.Generator().manual_seed(41+i) for i in range(len(obs))])
        self.assertEqual([r[0] for r in many],[r[0] for r in split])
    def test_raw_caches_survive_two_adam_steps_without_reusing_activations(self):
        obs=self.observations()[:2];reference=deepcopy(self.model)
        actions=[self.model.act(o,greedy=True)[0] for o in obs]
        opts=[torch.optim.Adam(m.parameters(),lr=1e-5) for m in (self.model,reference)]
        self.model.begin_training_inputs()
        try:
            for _ in range(2):
                for model,opt in zip((self.model,reference),opts):
                    opt.zero_grad();lp=model.evaluate_batch(obs,actions)[0];(-lp.sum()).backward();opt.step()
            for (name,p),q in zip(self.model.named_parameters(),reference.parameters()):
                torch.testing.assert_close(p,q,atol=3e-6,rtol=3e-5,msg=name)
            for encoder in (self.model.backbone.entity_encoder,self.model.backbone.resource_encoder,self.model.backbone.global_encoder):
                self.assertLessEqual(encoder._tensor_bytes,encoder.cache_limit)
                self.assertTrue(all(not t.requires_grad and t.grad_fn is None for t in encoder._tensor_cache.values()))
        finally:stats=self.model.end_training_inputs()
        self.assertGreater(sum(stats[k]['pack_hits'] for k in ('entity','resource','global')),0)
        self.assertGreater(sum(stats[k]['tensor_hits'] for k in ('entity','resource','global')),0)
        self.assertGreater(stats['spatial']['hits'],0)
        self.assertIsNone(self.model.backbone.resource_encoder._tensor_cache)
    def test_inference_cache_hits_and_parameter_load_invalidation(self):
        obs=self.observations()[1];encoder=self.model.backbone.resource_encoder
        roots=list(obs['typed_entities']['resources'])
        with torch.no_grad():
            a=encoder.encode_typed(roots);b=encoder.encode_typed(roots)
            torch.testing.assert_close(a,b,atol=0,rtol=0)
            self.assertGreater(encoder._stats['inference_hits'],0)
            encoder.output.weight.add_(.1)
            c=encoder.encode_typed(roots)
        self.assertFalse(torch.allclose(a,c))
        fresh=UnifiedV3Policy(self.model.config);fresh.load_state_dict(self.model.state_dict())
        with torch.no_grad():
            expected=fresh.backbone.resource_encoder.encode_typed(roots)
            torch.testing.assert_close(c,expected,atol=2e-6,rtol=2e-6)
            self.model.load_state_dict(fresh.state_dict())
            torch.testing.assert_close(encoder.encode_typed(roots),expected,atol=2e-6,rtol=2e-6)

    def test_inference_mode_and_device_move_do_not_reuse_invalid_tables(self):
        encoder=self.model.backbone.resource_encoder
        roots=list(self.observations()[1]['typed_entities']['resources'])
        with torch.inference_mode():a=encoder.encode_typed(roots)
        with torch.no_grad():b=encoder.encode_typed(roots)
        torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6)
        encoder.to('cpu')
        self.assertFalse(hasattr(encoder,'_feature_table'))
        with torch.no_grad():c=encoder.encode_typed(roots)
        torch.testing.assert_close(b,c,atol=2e-6,rtol=2e-6)
    def test_replicated_parallel_update_matches_single(self):
        obs=self.observations()[:2];reference=deepcopy(self.model)
        episodes=[]
        for i,o in enumerate(obs):
            action,lp,_,_=self.model.act(o)
            episodes.append(dict(layout_id='same',version=0,score=float(i*3),steps=[dict(observation=o,action=action,log_prob=lp)]))
        one=UnifiedGRPOLearner(self.model,epochs=1,window=2)
        two=UnifiedGRPOLearner(reference,epochs=1,window=2,devices=['cpu','cpu'])
        one.normalize_groups(episodes,2);one.update(deepcopy(episodes));two.update(deepcopy(episodes))
        for (name,p),q in zip(self.model.named_parameters(),reference.parameters()):
            # Batch reductions differ at float32 roundoff. Adam can amplify
            # this in near-zero/unidentifiable gradient directions (common
            # logit/key biases). Verify the synchronized gradient and actual
            # policy, rather than demanding every nuisance weight be equal.
            if p.grad is None:self.assertIsNone(q.grad,name)
            else:torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=1e-3,msg=name)
            self.assertTrue(torch.isfinite(q).all(),name)
        actions=[e['steps'][0]['action'] for e in episodes]
        with torch.no_grad():
            torch.testing.assert_close(self.model.evaluate_batch(obs,actions)[0],reference.evaluate_batch(obs,actions)[0],atol=1e-4,rtol=1e-4)

    def test_logical_256_window_microbatch_gradient_accumulation(self):
        obs=self.observations();other=deepcopy(self.model)
        actions=[self.model.act(o,greedy=True) for o in obs]
        records=[(dict(observation=o,action=a[0],log_prob=a[1]),(-1.)**i,1/3) for i,(o,a) in enumerate(zip(obs,actions))]
        self.model.replay_batch_limit=1;other.replay_batch_limit=4
        learners=[UnifiedGRPOLearner(m,epochs=1,window=256) for m in (self.model,other)]
        results=[learner._shard(model,records,0) for learner,model in zip(learners,(self.model,other))]
        self.assertEqual([r['count'] for r in results],[3,3])
        self.assertAlmostEqual(results[0]['loss'],results[1]['loss'],places=5)
        for (name,p),q in zip(self.model.named_parameters(),other.parameters()):
            if p.grad is None:self.assertIsNone(q.grad,name)
            else:torch.testing.assert_close(p.grad,q.grad,atol=1e-4,rtol=1e-3,msg=name)

    def test_spatial_replay_caches_inputs_without_device_readback(self):
        from coc_battle.v3_positions import ENCODING
        from training import v3_batched_actor
        obs=[fixture(),fixture()]
        # Same coarse tile, different legal half-tiles and offset masks.
        obs[1]['legal_actions'][0]['position_mask'][:]=False
        obs[1]['legal_actions'][0]['position_mask'][4,3]=True
        obs=[restore(prepare(o,{},wire=True),{}) for o in obs]
        actions=[]
        for o,x,y in zip(obs,(7,300),(300,7)):
            spec=o['legal_actions'][0]
            actions.append(dict(protocol=o['protocol'],position_encoding=ENCODING,
                choices=[dict(field=t['field'],value=t['value']) for t in spec['choices']],
                quantity=1,position=dict(cell=101,offset_x=x,offset_y=y),field_active=spec['field_active']))
        reference=deepcopy(self.model)
        optimizers=[torch.optim.Adam(m.parameters(),lr=1e-5) for m in (self.model,reference)]
        self.model.begin_training_inputs()
        try:
            for epoch in range(2):
                optimizers[0].zero_grad();optimizers[1].zero_grad()
                with patch.object(torch.Tensor,'cpu',side_effect=AssertionError('Replay must use recorded coordinates')):
                    if epoch:
                        with patch.object(v3_batched_actor,'offset_masks',side_effect=AssertionError('Raw masks must be reused')):
                            lp=self.model.evaluate_batch(obs,actions)[0]
                    else:lp=self.model.evaluate_batch(obs,actions)[0]
                expected=reference.evaluate_batch(obs,actions)[0]
                torch.testing.assert_close(lp,expected,atol=3e-5,rtol=3e-5)
                (-lp.sum()).backward();(-expected.sum()).backward()
                for (name,p),q in zip(self.model.named_parameters(),reference.parameters()):
                    if p.grad is None:self.assertIsNone(q.grad,name)
                    else:torch.testing.assert_close(p.grad,q.grad,atol=1e-4,rtol=1e-3,msg=name)
                for opt in optimizers:opt.step()
            self.assertTrue(all(not t.requires_grad and t.grad_fn is None for t in self.model._input_tensors.values()))
        finally:stats=self.model.end_training_inputs()
        self.assertGreater(stats['actor_metadata_hits'],0)
        self.assertGreater(stats['actor_cache_hits'],0)
        self.assertIsNone(self.model._input_metadata)

    def test_replay_uses_training_budget_without_inference_resplitting(self):
        o=self.observations()[2]
        action=self.model.act(o,greedy=True)[0]
        self.model.batch_limit=1
        self.model.replay_batch_limit=8
        self.model.replay_token_budget=25000
        batches=[]
        hook=self.model.backbone.encoder.register_forward_pre_hook(lambda m,args:batches.append(args[0].shape[0]))
        try:self.model.evaluate_batch([o]*8,[action]*8)
        finally:hook.remove()
        self.assertEqual(batches,[8])

    def test_large_raw_input_survives_all_ppo_passes(self):
        import numpy as np
        encoder=self.model.backbone.resource_encoder
        # A real shard exceeded the old 32 MiB budget, repeatedly missing the
        # cache. Exercise retention above that boundary without a model graph.
        raw=np.zeros(10*1024*1024,dtype=np.float32)
        encoder.begin_training_inputs()
        try:
            first=encoder.tensor('large-resource-input',raw,torch.float32)
            with patch.object(torch,'as_tensor',side_effect=AssertionError('Input must survive all PPO passes')):
                for _ in range(3):self.assertIs(encoder.tensor('large-resource-input',raw,torch.float32),first)
        finally:stats=encoder.end_training_inputs()
        self.assertEqual(stats['tensor_hits'],3)
        self.assertIsNone(encoder._tensor_cache)

if __name__=='__main__':unittest.main()
