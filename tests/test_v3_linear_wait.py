"""Native-tick wait quantities, legal conditional probabilities, and old checkpoints."""
import math
import tempfile
import unittest
from unittest.mock import patch

import torch

from coc_battle.unified_actions import leaf,resolve,token
from training.unified_policy import QuantityHead,policy_from_manifest
from training.unified_parallel_policy import UnifiedParallelPolicy,ParallelQuantityHead
from training.unified_v3_policy import UnifiedV3Config
from training.unified_learner import UnifiedGRPOLearner
from tests.test_v3_parallel_policy import rich_observation,action_for


LINEAR='quantity-is-native-ticks-v1'
EXPONENTIAL='index 1..9 maps to actual 8*2**(index-1) tick features'
QUANTITIES=(1,2,7,8,9,16,1025,2048)


def skill_and_wait(maximum=2048):
    observation=rich_observation()
    resource=observation['typed_entities']['resources'][0]
    observation['legal_actions']=[
        leaf('activate_hero_ability',[token('source','army'),token('resource',28000000,resource)],
             data=28000000,source='army'),
        leaf('wait',maximum=maximum,quantity=True)]
    return observation


class LinearWaitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(17)
        self.config=UnifiedV3Config(encoder_layers=1,decoder_layers=1,feedforward=256,
            recursive_encoder='gated',spatial_grid_size=10,attribute_encoding='typed',
            spatial_pooling='weighted',frontend_sharing='shared')
        self.model=UnifiedParallelPolicy(self.config)

    def test_default_features_are_actual_ticks_and_match_original_quantity_head(self):
        self.assertEqual(self.model.checkpoint_manifest()['wait_quantity_encoding'],LINEAR)
        self.assertEqual(self.model.quantity_head.encoding,LINEAR)
        reference=QuantityHead(self.config.width)
        reference.load_state_dict(self.model.quantity_head.state_dict(),strict=True)
        values=torch.tensor(QUANTITIES);seen=[]
        hook=self.model.quantity_head.values.register_forward_pre_hook(
            lambda module,args:seen.append(args[0].detach().clone()))
        try:actual=self.model.quantity_head.embeddings(values,2048,True)
        finally:hook.remove()
        torch.testing.assert_close(actual,reference.embeddings(values,2048,True),atol=0,rtol=0)
        ticks=values.float()
        expected=torch.stack((ticks/2048,torch.log1p(ticks)/math.log(2049),ticks/2048,
                              torch.ones_like(ticks),torch.ones_like(ticks)),-1)
        torch.testing.assert_close(seen[0],expected,atol=0,rtol=0)
        # A short remaining battle changes only the legal maximum, not tick units.
        values=torch.tensor([1,2,7])
        torch.testing.assert_close(self.model.quantity_head.embeddings(values,7,True),
            reference.embeddings(values,7,True),atol=0,rtol=0)
        # Troop/spell count features continue to use the same shared head.
        torch.testing.assert_close(self.model.quantity_head.embeddings(values,7,False),
            reference.embeddings(values,7,False),atol=0,rtol=0)

    def test_fresh_wait_quantity_is_uniform_independently_of_skill_choice(self):
        for precision in ('fp32','bf16'):
            with self.subTest(precision=precision):
                self.model.compute_precision=precision
                observations=[skill_and_wait(7),skill_and_wait(2048)]
                with torch.no_grad(),self.model.compute_context():
                    predictions=self.model.parallel_predictions(observations)
                torch.testing.assert_close(predictions['choice'].softmax(-1),
                    torch.full((2,2),.5),atol=0,rtol=0)
                quantity=predictions['quantity'].softmax(-1)
                torch.testing.assert_close(quantity[0,:7],torch.full((7,),1/7),atol=1e-7,rtol=1e-6)
                self.assertTrue(torch.isneginf(predictions['quantity'][0,7:]).all())
                self.assertEqual(float(quantity[0,7:].sum()),0.)
                torch.testing.assert_close(quantity[1],torch.full((2048,),1/2048),atol=0,rtol=0)
                observation=observations[1]
                actions=[action_for(observation,0)]+[action_for(observation,1,q) for q in QUANTITIES]
                logp,_,regularizer=self.model.evaluate_batch([observation]*len(actions),actions)
                expected=torch.tensor([math.log(.5)]+[math.log(.5/2048)]*len(QUANTITIES))
                torch.testing.assert_close(logp.detach(),expected,atol=2e-6,rtol=1e-6)
                self.assertTrue(torch.isfinite(regularizer).all())
                self.assertAlmostEqual(float((logp[0].exp()+2048*logp[1].exp()).detach()),1.,places=6)

    def test_wait_migration_preserves_learned_duration_embeddings_and_scores(self):
        legacy=ParallelQuantityHead(self.config.width,encoding=EXPONENTIAL)
        context=torch.randn(self.config.width)
        optimizer=torch.optim.Adam(legacy.parameters(),lr=.003)
        # Use a nonuniform, updated head: equality must not rely on zero scores.
        (-legacy(context,9,True).log_softmax(-1)[5]).backward()
        optimizer.step()
        linear=ParallelQuantityHead(self.config.width,encoding=LINEAR)
        linear.load_state_dict(legacy.state_dict(),strict=True)
        for maximum in (9,3):
            with self.subTest(legacy_maximum=maximum):
                indices=torch.arange(1,maximum+1)
                ticks=8*2**(indices-1);maximum_ticks=int(ticks[-1])
                with torch.no_grad():
                    old_keys=legacy.embeddings(indices,maximum,True)
                    new_keys=linear.embeddings(ticks,maximum_ticks,True)
                    old_query=legacy.query(context);new_query=linear.query(context)
                    old_bias=legacy.bias(old_keys).squeeze(-1)
                    new_bias=linear.bias(new_keys).squeeze(-1)
                    old_scores=(old_keys*old_query).sum(-1)/math.sqrt(self.config.width)+old_bias
                    new_scores=(new_keys*new_query).sum(-1)/math.sqrt(self.config.width)+new_bias
                for before,after in ((old_keys,new_keys),(old_query,new_query),
                                     (old_bias,new_bias),(old_scores,new_scores)):
                    torch.testing.assert_close(before,after,atol=0,rtol=0)
                self.assertGreater(float(old_scores.max()-old_scores.min()),1e-5)
        # Legal support expands between old durations; its softmax probabilities
        # may change even though the learned score of each old duration survives.

    def test_illegal_quantities_are_rejected_and_supported_values_are_not_clamped(self):
        observation=skill_and_wait(2048)
        for quantity in QUANTITIES:
            action=action_for(observation,1,quantity)
            spec=resolve(observation,action)
            self.assertNotIn('wait_durations',spec['execution'])
            self.assertEqual(action['quantity'],quantity)
        for maximum in (1,7,2048):
            observation=skill_and_wait(maximum)
            for quantity in (0,maximum+1):
                with self.subTest(maximum=maximum,quantity=quantity):
                    with self.assertRaisesRegex(ValueError,'quantity'):
                        self.model.evaluate_batch([observation],[action_for(observation,1,quantity)])
        for maximum in (0,2049):
            observation=skill_and_wait()
            observation['legal_actions'][-1]['maximum']=maximum
            with self.assertRaisesRegex(ValueError,'quantity|wait|range'):
                self.model.parallel_predictions([observation])

    def test_incompatible_execution_duration_mapping_is_rejected(self):
        observation=skill_and_wait(9)
        observation['legal_actions'][-1]['execution']['wait_durations']=[8*2**i for i in range(9)]
        with self.assertRaisesRegex(ValueError,'wait|duration'):
            self.model.parallel_predictions([observation])
        legacy=UnifiedParallelPolicy(self.config,wait_quantity_encoding=EXPONENTIAL)
        observation['legal_actions'][-1]['execution']['wait_durations']=[i+1 for i in range(9)]
        with self.assertRaisesRegex(ValueError,'wait|duration'):
            legacy.parallel_predictions([observation])

    def test_linear_wait_sampling_and_replay_keep_same_actual_tick_quantity(self):
        observation=skill_and_wait(2048)
        observation['legal_actions']=observation['legal_actions'][1:]
        results=self.model.act_batch([observation]*8,
            generators=[torch.Generator().manual_seed(900+i) for i in range(8)])
        actions=[result[0] for result in results]
        self.assertTrue(any(action['quantity']>9 for action in actions))
        for action in actions:
            self.assertGreaterEqual(action['quantity'],1)
            self.assertLessEqual(action['quantity'],2048)
            resolve(observation,action)
        replay,_,_=self.model.evaluate_batch([observation]*8,actions)
        torch.testing.assert_close(replay.detach(),torch.tensor([result[1] for result in results]),atol=1e-6,rtol=1e-6)

    def test_all_three_heads_still_compute_before_choice_with_full_wait_range(self):
        observation=rich_observation()
        observation['legal_actions'][-1]=leaf('wait',maximum=2048,quantity=True)
        events=[]
        hooks=[self.model.choice_head.register_forward_hook(lambda *args:events.append('choice')),
               self.model.quantity_head.query.register_forward_hook(lambda *args:events.append('quantity')),
               self.model.position_head.query.register_forward_hook(lambda *args:events.append('position'))]
        original=self.model.sample_indices
        def sample(logits,**kwargs):
            if logits.shape==torch.Size([1,len(observation['legal_actions'])]):events.append('draw')
            return original(logits,**kwargs)
        try:
            with patch.object(self.model,'sample_indices',side_effect=sample):
                self.model.act(observation,greedy=True)
        finally:
            for hook in hooks:hook.remove()
        for head in ('choice','quantity','position'):
            self.assertLess(events.index(head),events.index('draw'))

    def test_exponential_checkpoint_stays_exponential_and_strictly_restores(self):
        for probability_contract,head_initialization in (
            ('flat-candidates-uniform-coordinates-v1','independent-uniform-legal-support-v1'),
            ('flat-candidates-uniform-coordinates-v1','random-heads-v1'),
            ('operation-balanced-hierarchical-v1','random-heads-v1')):
            with self.subTest(probability_contract=probability_contract,head_initialization=head_initialization):
                legacy=UnifiedParallelPolicy(self.config,probability_contract=probability_contract,
                    head_initialization=head_initialization,wait_quantity_encoding=EXPONENTIAL)
                manifest=legacy.checkpoint_manifest();restored=policy_from_manifest(manifest)
                restored.load_state_dict(legacy.state_dict(),strict=True)
                self.assertEqual(restored.checkpoint_manifest(),manifest)
                self.assertEqual(restored.quantity_head.encoding,EXPONENTIAL)
                observation=skill_and_wait(9)
                observation['legal_actions'][-1]['execution']['wait_durations']=[8*2**i for i in range(9)]
                actions=[action_for(observation,1,q) for q in (1,2,9)]
                expected=legacy.evaluate_batch([observation]*3,actions)
                actual=restored.evaluate_batch([observation]*3,actions)
                for before,after in zip(expected,actual):
                    torch.testing.assert_close(before,after,atol=0,rtol=0)
                values=torch.tensor([1,2,9]);seen=[]
                hook=restored.quantity_head.values.register_forward_pre_hook(
                    lambda module,args:seen.append(args[0].detach().clone()))
                try:restored.quantity_head.embeddings(values,9,True)
                finally:hook.remove()
                torch.testing.assert_close(seen[0][:,0]*2048,torch.tensor([8.,16.,2048.]),atol=0,rtol=0)
                with tempfile.TemporaryDirectory() as directory:
                    path=directory+'/legacy.pt';UnifiedGRPOLearner(legacy).save(path)
                    loaded=policy_from_manifest(manifest);UnifiedGRPOLearner(loaded).load(path)
                    for name,value in legacy.state_dict().items():
                        self.assertTrue(torch.equal(value,loaded.state_dict()[name]),name)
                    with self.assertRaisesRegex(ValueError,'manifest'):
                        UnifiedGRPOLearner(self.model).load(path)

    def test_unknown_wait_encoding_is_rejected_without_silent_migration(self):
        manifest=self.model.checkpoint_manifest()
        manifest['wait_quantity_encoding']='unknown'
        with self.assertRaises(ValueError):policy_from_manifest(manifest)
        with self.assertRaises(ValueError):
            UnifiedParallelPolicy(self.config,wait_quantity_encoding='unknown')


if __name__=='__main__':unittest.main()
