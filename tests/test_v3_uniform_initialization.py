"""Fresh-model independent uniform heads, their first updates, and compatibility."""
from copy import deepcopy
import math
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr
from coc_battle.unified_actions import leaf,token,resolve
from coc_battle.v3_positions import offset_masks
from training.unified_policy import policy_from_manifest
from training.unified_v3_policy import UnifiedV3Config
from training.unified_parallel_policy import UnifiedParallelPolicy
from training.unified_learner import UnifiedGRPOLearner
from tests.test_v3_architecture import fixture
from tests.test_v3_parallel_policy import action_for
from tests.test_v3_parallel_flat_policy import unequal_quadrant_mask,FLAT,LEGACY

UNIFORM='independent-uniform-legal-support-v1'
RANDOM='random-heads-v1'


def two_choices(phase):
    observation=fixture();observation['phase']=phase
    troop=observation['typed_entities']['resources'][0]
    spell=node(26000000,'resource',attributes=[attr('remaining_count',5)])
    observation['typed_entities']['resources'].append(spell)
    masks=[np.zeros((100,100),bool),unequal_quadrant_mask()];masks[0][0,0]=True
    operations=('add_troop','add_spell') if phase=='draft' else ('deploy_troop','cast_spell')
    leaves=[]
    for i,(operation,resource) in enumerate(zip(operations,(troop,spell))):
        fields=[token('resource',(4000000,26000000)[i],resource)]
        if phase=='battle':fields.insert(0,token('source','army'))
        leaves.append(leaf(operation,fields,maximum=(1,5)[i],quantity=True,
            spatial=phase=='battle',position_mask=masks[i] if phase=='battle' else None,
            data=(4000000,26000000)[i],source='army'))
    observation['legal_actions']=leaves
    return observation


def score_outputs(model):
    return dict(choice=model.choice_head.row[-1],quantity_query=model.quantity_head.query[-1],
        quantity_bias=model.quantity_head.bias,position_query=model.position_head.query[-1],
        position_bias=model.position_head.bias,x=model.position_head.offset_x[-1],
        y=model.position_head.offset_y[-1])


class UniformInitializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        self.config=UnifiedV3Config(encoder_layers=1,decoder_layers=1,feedforward=256,
            recursive_encoder='gated',spatial_grid_size=10,attribute_encoding='typed',
            spatial_pooling='weighted',frontend_sharing='shared')

    def fresh(self,seed=17,precision='fp32',**kwargs):
        torch.manual_seed(seed);model=UnifiedParallelPolicy(self.config,**kwargs)
        model.compute_precision=precision
        return model

    def test_fresh_multiseed_draft_battle_heads_and_all_joint_actions_match_theory(self):
        # No parameter is manually zeroed anywhere in this test module.
        for seed in (0,17,911):
            for precision in ('fp32','bf16'):
                model=self.fresh(seed,precision)
                for phase in ('draft','battle'):
                    with self.subTest(seed=seed,precision=precision,phase=phase):
                        observation=two_choices(phase)
                        with torch.no_grad(),model.compute_context():
                            predictions=model.parallel_predictions([observation])
                        choice=predictions['choice'].softmax(-1)[0]
                        quantity=predictions['quantity'].softmax(-1)
                        torch.testing.assert_close(choice,torch.tensor([.5,.5]),atol=0,rtol=0)
                        torch.testing.assert_close(quantity[0],torch.tensor([1.,0.,0.,0.,0.]),atol=0,rtol=0)
                        torch.testing.assert_close(quantity[1],torch.full((5,),.2),atol=1e-7,rtol=1e-6)
                        actions=[action_for(observation,0,1)]+[action_for(observation,1,q) for q in range(1,6)]
                        areas=[1,1] if phase=='draft' else [int(spec['position_mask'].sum())*256**2 for spec in observation['legal_actions']]
                        theoretical=torch.tensor([math.log(.5/areas[0])]+[math.log(.1/areas[1])]*5)
                        lp,_,regularizer=model.evaluate_batch([observation]*6,actions)
                        torch.testing.assert_close(lp.detach(),theoretical,atol=3e-6,rtol=1e-6)
                        marginals=lp.detach().exp()*torch.tensor([areas[0]]+[areas[1]]*5)
                        torch.testing.assert_close(marginals,torch.tensor([.5,.1,.1,.1,.1,.1]),atol=3e-7,rtol=3e-6)
                        self.assertAlmostEqual(float(marginals.sum()),1.,places=5)
                        self.assertTrue(torch.isfinite(regularizer).all())
                        sampled=model.act(observation,generator=torch.Generator().manual_seed(63))
                        spec=resolve(observation,sampled[0]);index=observation['legal_actions'].index(spec)
                        self.assertAlmostEqual(sampled[1],math.log((.5,.1)[index]/areas[index]),places=5)

    def test_fresh_spatial_support_is_uniform_and_independent_of_other_heads(self):
        for seed in (8,29):
            for precision in ('fp32','bf16'):
                model=self.fresh(seed,precision);observation=two_choices('battle')
                changed=deepcopy(observation)
                changed['legal_actions'][0]['position_mask']=np.ones((100,100),bool)
                changed['legal_actions'][1]['maximum']=9
                with torch.no_grad(),model.compute_context():
                    original=model.parallel_predictions([observation]);expanded=model.parallel_predictions([changed])
                torch.testing.assert_close(original['choice'].softmax(-1),expanded['choice'].softmax(-1),atol=0,rtol=0)
                torch.testing.assert_close(original['quantity'].softmax(-1)[1],torch.full((5,),.2),atol=1e-7,rtol=1e-6)
                torch.testing.assert_close(expanded['quantity'].softmax(-1)[1],torch.full((9,),1/9),atol=1e-7,rtol=1e-6)
                torch.testing.assert_close(original['position'].softmax(-1)[1,:4],torch.tensor([.1,.2,.3,.4]),atol=1e-7,rtol=1e-6)
                torch.testing.assert_close(expanded['position'].softmax(-1)[0],torch.full((2500,),1/2500),atol=1e-8,rtol=1e-6)
                actions=[]
                for cell in range(4):
                    for x in (0,255,256,511):
                        mask=observation['legal_actions'][1]['position_mask']
                        if not offset_masks(mask,cell)[x]:continue
                        ys=np.flatnonzero(offset_masks(mask,cell,x))
                        action=action_for(observation,1,3)
                        action['position']=dict(cell=cell,offset_x=x,offset_y=int(ys[-1]))
                        resolve(observation,action);actions.append(action)
                probabilities,_,_=model.evaluate_batch([observation]*len(actions),actions)
                expected=math.log(.1/(10*256**2))
                torch.testing.assert_close(probabilities.detach(),torch.full_like(probabilities,expected),atol=3e-6,rtol=1e-6)

    def test_initializer_zeros_only_seven_scoring_layers_and_keeps_hidden_features_random(self):
        model=self.fresh()
        self.assertEqual(model.head_initialization,UNIFORM)
        self.assertEqual(model.checkpoint_manifest()['wait_quantity_encoding'],'quantity-is-native-ticks-v1')
        for name,layer in score_outputs(model).items():
            self.assertEqual(int(layer.weight.count_nonzero()),0,name)
            self.assertEqual(int(layer.bias.count_nonzero()),0,name)
        for layer in (model.choice_head.row[0][0],model.quantity_head.values[0],
                      model.position_head.key[0],model.position_head.offset_context[0],model.row_projection[0]):
            self.assertGreater(int(layer.weight.count_nonzero()),0)
        other=self.fresh(18)
        self.assertFalse(torch.equal(model.position_head.key[0].weight,other.position_head.key[0].weight))

    def test_first_step_trains_all_scoring_layers_then_upstream_layers_and_breaks_symmetry(self):
        for precision in ('fp32','bf16'):
            with self.subTest(precision=precision):
                model=self.fresh(17,precision);observation=two_choices('battle')
                action=action_for(observation,1,5);action['position']=dict(cell=2,offset_x=511,offset_y=0)
                optimizer=torch.optim.Adam(model.parameters(),lr=.003)
                lp,_,regularizer=model.evaluate_batch([observation],[action])
                (-lp.mean()-.003*regularizer.mean()).backward()
                for name,layer in score_outputs(model).items():
                    self.assertIsNotNone(layer.weight.grad,name)
                    self.assertTrue(torch.isfinite(layer.weight.grad).all(),name)
                    self.assertGreater(float(layer.weight.grad.abs().sum()),0,name)
                for module in (model.backbone,model.decoder):
                    gradients=[p.grad for p in module.parameters() if p.grad is not None]
                    self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                    self.assertEqual(sum(float(g.abs().sum()) for g in gradients),0.)
                optimizer.step();optimizer.zero_grad(set_to_none=True)
                with torch.no_grad(),model.compute_context():prediction=model.parallel_predictions([observation])
                self.assertFalse(torch.allclose(prediction['choice'].softmax(-1)[0],torch.tensor([.5,.5]),atol=1e-6,rtol=1e-6))
                self.assertFalse(torch.allclose(prediction['quantity'].softmax(-1)[1],torch.full((5,),.2),atol=1e-6,rtol=1e-6))
                lp,_,regularizer=model.evaluate_batch([observation],[action])
                (-lp.mean()-.003*regularizer.mean()).backward()
                for name,module in (('backbone',model.backbone),('decoder',model.decoder),
                    ('choice_hidden',model.choice_head.row[0]),('quantity_keys',model.quantity_head.values),
                    ('position_keys',model.position_head.key),('position_context',model.position_head.offset_context)):
                    gradients=[p.grad for p in module.parameters() if p.grad is not None]
                    self.assertTrue(gradients,name)
                    self.assertTrue(all(torch.isfinite(g).all() for g in gradients),name)
                    self.assertGreater(sum(float(g.abs().sum()) for g in gradients),0,name)

    def test_train_eval_state_load_and_checkpoint_resume_do_not_reinitialize_scores(self):
        model=self.fresh();observation=two_choices('draft');action=action_for(observation,1,5)
        optimizer=torch.optim.Adam(model.parameters(),lr=.01)
        lp,_,_=model.evaluate_batch([observation],[action]);(-lp.mean()).backward();optimizer.step()
        learned={name:value.detach().clone() for name,value in model.state_dict().items()}
        self.assertGreater(int(model.choice_head.row[-1].weight.count_nonzero()),0)
        model.eval();model.train();model.act(observation,greedy=True)
        for name,value in learned.items():self.assertTrue(torch.equal(value,model.state_dict()[name]),name)
        restored=policy_from_manifest(model.checkpoint_manifest());restored.load_state_dict(learned,strict=True)
        restored.eval();restored.train()
        for name,value in learned.items():self.assertTrue(torch.equal(value,restored.state_dict()[name]),name)
        with tempfile.TemporaryDirectory() as directory:
            path=directory+'/uniform.pt';learner=UnifiedGRPOLearner(model);learner.save(path)
            loaded=policy_from_manifest(model.checkpoint_manifest());UnifiedGRPOLearner(loaded).load(path)
            for name,value in learned.items():self.assertTrue(torch.equal(value,loaded.state_dict()[name]),name)

    def test_old_random_and_new_uniform_factory_roundtrip_are_explicit_and_strict(self):
        linear='quantity-is-native-ticks-v1'
        legacy_wait='index 1..9 maps to actual 8*2**(index-1) tick features'
        for contract,initialization,wait_encoding in ((FLAT,UNIFORM,linear),(FLAT,RANDOM,linear),
                (FLAT,UNIFORM,legacy_wait),(FLAT,RANDOM,legacy_wait),(LEGACY,RANDOM,legacy_wait)):
            model=self.fresh(probability_contract=contract,head_initialization=initialization,
                wait_quantity_encoding=wait_encoding)
            manifest=model.checkpoint_manifest();restored=policy_from_manifest(manifest)
            restored.load_state_dict(model.state_dict(),strict=True)
            self.assertEqual(restored.head_initialization,initialization)
            self.assertEqual(restored.probability_contract,contract)
            self.assertEqual(restored.checkpoint_manifest()['wait_quantity_encoding'],wait_encoding)
            self.assertEqual(restored.checkpoint_manifest(),manifest)
            if initialization==UNIFORM:self.assertEqual(manifest['head_initialization'],UNIFORM)
            else:
                self.assertNotIn('head_initialization',manifest)
                self.assertGreater(int(restored.choice_head.row[-1].weight.count_nonzero()),0)
            for name,value in model.state_dict().items():self.assertTrue(torch.equal(value,restored.state_dict()[name]),name)
        invalid=self.fresh().checkpoint_manifest();invalid['head_initialization']='unknown'
        with self.assertRaisesRegex(ValueError,'initialization'):policy_from_manifest(invalid)
        with tempfile.TemporaryDirectory() as directory:
            path=directory+'/old-random-flat.pt'
            UnifiedGRPOLearner(self.fresh(head_initialization=RANDOM)).save(path)
            with self.assertRaisesRegex(ValueError,'manifest'):UnifiedGRPOLearner(self.fresh()).load(path)


if __name__=='__main__':unittest.main()
