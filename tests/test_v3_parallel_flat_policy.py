"""Complete-signature equality and neutral legal-coordinate spatial support."""
from copy import deepcopy
import math
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from coc_battle.unified_actions import leaf,token,resolve
from coc_battle.v3_positions import offset_masks,legal,ENCODING
from training.unified_policy import policy_from_manifest
from training.unified_v3_policy import UnifiedV3Config
from training.unified_parallel_policy import (UnifiedParallelPolicy,FlatChoiceHead,ParallelChoiceHead,
    coordinate_support,support_log_reference,position_exploration)
from training.unified_learner import UnifiedGRPOLearner
from tests.test_v3_parallel_policy import rich_observation,action_for

FLAT='flat-candidates-uniform-coordinates-v1'
LEGACY='operation-balanced-hierarchical-v1'


def unequal_quadrant_mask():
    mask=np.zeros((100,100),bool)
    # Four adjacent cells have one, two, three and four legal quadrants.
    # The three-quadrant cell has two legal y halves for left x and one for right x.
    for x,quadrants in enumerate(([(0,0)],[(0,0),(1,1)],[(0,0),(1,0),(0,1)],
                                 [(0,0),(1,0),(0,1),(1,1)])):
        for yhalf,xhalf in quadrants:mask[yhalf,2*x+xhalf]=True
    return mask


class ParallelFlatPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(63)
        self.config=UnifiedV3Config(encoder_layers=1,decoder_layers=1,feedforward=256,
            recursive_encoder='gated',spatial_grid_size=10,attribute_encoding='typed',
            spatial_pooling='weighted',frontend_sharing='shared')
        self.model=UnifiedParallelPolicy(self.config)
        self.observation=rich_observation()

    def spatial_observation(self):
        observation=deepcopy(self.observation)
        observation['legal_actions']=observation['legal_actions'][:1]
        observation['legal_actions'][0]['position_mask']=unequal_quadrant_mask()
        return observation

    def neutral_position(self):
        with torch.no_grad():
            for parameter in self.model.position_head.parameters():parameter.zero_()

    def capture_position(self,observation,action):
        predictions=self.model.parallel_predictions([observation]);captured=[]
        original=self.model.sample_indices
        def sample(logits,**kwargs):
            if logits.requires_grad:logits.retain_grad()
            captured.append(logits)
            return original(logits,**kwargs)
        with patch.object(self.model,'sample_indices',side_effect=sample):
            result=self.model._position_predictions(predictions,[action],[0],False,None)
        return predictions,captured,result

    def test_twenty_deploy_and_one_wait_equal_scores_are_each_one_twentyfirst(self):
        observation=self.spatial_observation();resource=observation['typed_entities']['resources'][0]
        mask=observation['legal_actions'][0]['position_mask']
        observation['legal_actions']=[leaf('deploy_troop',[
            token('source','army'),token('resource',4000000+i,resource)],maximum=1+i%5,
            quantity=True,spatial=True,position_mask=mask,data=4000000+i,source='army') for i in range(20)]
        observation['legal_actions'].append(leaf('wait',maximum=2048,quantity=True))
        with torch.no_grad():
            for parameter in self.model.choice_head.parameters():parameter.zero_()
            probability=self.model.parallel_predictions([observation])['choice'].softmax(-1)[0]
        self.assertEqual(self.model.probability_contract,FLAT)
        self.assertIsInstance(self.model.choice_head,FlatChoiceHead)
        torch.testing.assert_close(probability,torch.full((21,),1/21),atol=1e-7,rtol=1e-6)
        self.assertAlmostEqual(float(probability[:20].sum()),20/21,places=6)

    def test_choice_permutation_and_other_observation_padding_preserve_probabilities(self):
        # Test trained/non-neutral scores as well as the neutral initializer.
        with torch.no_grad():self.model.choice_head.row[-1].weight.normal_(std=.1)
        original=self.observation;permuted=deepcopy(original);order=[5,2,0,4,1,3]
        permuted['legal_actions']=[permuted['legal_actions'][i] for i in order]
        short=deepcopy(original);short['legal_actions']=short['legal_actions'][-1:]
        with torch.no_grad():
            baseline=self.model.parallel_predictions([original])['choice'].softmax(-1)[0]
            swapped=self.model.parallel_predictions([permuted])['choice'].softmax(-1)[0]
            padded=self.model.parallel_predictions([short,original])['choice']
        torch.testing.assert_close(swapped,baseline[order],atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(padded.softmax(-1)[1],baseline,atol=2e-6,rtol=1e-5)
        self.assertTrue(torch.isneginf(padded[0,1:]).all())
        self.assertEqual(float(padded.softmax(-1)[0,0]),1.)
        self.assertEqual(float(padded.softmax(-1)[0,1:].sum()),0.)

    def test_quantity_and_position_support_sizes_do_not_reweight_choice(self):
        original=self.observation;expanded=deepcopy(original)
        for spec in expanded['legal_actions']:
            if spec['field_active']['position']:spec['position_mask']=np.ones((100,100),bool)
            if spec['field_active']['quantity'] and spec['choices'][0]['value']!='wait':spec['maximum']=17
        with torch.no_grad():
            before=self.model.parallel_predictions([original])['choice'].softmax(-1)
            after=self.model.parallel_predictions([expanded])['choice'].softmax(-1)
            for head in (self.model.quantity_head,self.model.position_head):
                for parameter in head.parameters():parameter.add_(torch.randn_like(parameter)*.2)
            changed_heads=self.model.parallel_predictions([expanded])['choice'].softmax(-1)
        torch.testing.assert_close(before,after,atol=1e-7,rtol=1e-6)
        torch.testing.assert_close(after,changed_heads,atol=0,rtol=0)

    def test_neutral_spatial_logits_are_uniform_over_all_legal_native_coordinates(self):
        observation=self.spatial_observation();mask=unequal_quadrant_mask();self.neutral_position()
        support=coordinate_support(mask)
        np.testing.assert_array_equal(support[:4],[1,2,3,4])
        self.assertEqual(int(support[4:].sum()),0)
        expected=1/(int(mask.sum())*256**2)
        # Probe both edges of every legal native quadrant. No enumeration of
        # 655360 coordinates is needed: x/y distributions are checked in full.
        for cell in range(4):
            for x in (0,255,256,511):
                if not offset_masks(mask,cell)[x]:continue
                ys=np.flatnonzero(offset_masks(mask,cell,x))
                action=action_for(observation,0)
                action['position']=dict(cell=cell,offset_x=x,offset_y=int(ys[-1]))
                _,logits,result=self.capture_position(observation,action)
                cell_p,x_p,y_p=[value.softmax(-1)[0] for value in logits]
                torch.testing.assert_close(cell_p[:4],torch.tensor([.1,.2,.3,.4]),atol=1e-7,rtol=1e-6)
                self.assertEqual(float(cell_p[4:].sum()),0.)
                x_counts=coordinate_support(mask,cell)
                torch.testing.assert_close(x_p,torch.tensor(x_counts/x_counts.sum(),dtype=x_p.dtype),atol=1e-8,rtol=1e-6)
                expected_y=torch.tensor(offset_masks(mask,cell,x),dtype=y_p.dtype)/len(ys)
                torch.testing.assert_close(y_p,expected_y,atol=1e-8,rtol=1e-6)
                self.assertAlmostEqual(float(result[3].exp()),expected,delta=expected*3e-6)
                self.assertLess(float(result[4].abs().max()),3e-6)
                self.assertTrue(legal(mask,action['position'],ENCODING))
                resolve(observation,action)

    def test_local_position_regularizer_is_negative_kl_and_neutral_gradient_is_zero(self):
        counts=np.array([[1.,2.,0.,4.],[0.,1.,3.,2.]])
        reference=torch.tensor(support_log_reference(counts),dtype=torch.float64)
        self.assertTrue(torch.isfinite(reference).all())
        self.assertTrue((reference[torch.tensor(counts==0)]==0).all())
        for neutral in (True,False):
            learned=torch.zeros_like(reference) if neutral else torch.tensor([[.1,-.8,.2,.9],[.3,.5,-.2,.8]],dtype=torch.float64)
            learned.requires_grad_()
            logits=(learned+torch.tensor(np.log(np.maximum(counts,1)),dtype=torch.float64)).masked_fill(torch.tensor(counts==0),-torch.inf)
            distribution=torch.distributions.Categorical(logits=logits)
            actual=position_exploration(logits,distribution.entropy(),reference)
            q=torch.tensor(counts/counts.sum(-1,keepdims=True),dtype=torch.float64)
            p=distribution.probs
            expected=torch.stack([-(p[i,mask]*(p[i,mask].log()-q[i,mask].log())).sum()
                                  for i,mask in enumerate(torch.tensor(counts>0))])
            torch.testing.assert_close(actual,expected,atol=8e-8,rtol=1e-6)
            actual.sum().backward()
            self.assertTrue(torch.isfinite(learned.grad).all())
            self.assertEqual(float(learned.grad[torch.tensor(counts==0)].abs().sum()),0.)
            if neutral:
                self.assertLess(float(actual.abs().max()),8e-8)
                self.assertLess(float(learned.grad.abs().max()),5e-8)
            else:
                self.assertTrue((actual<0).all())
                self.assertGreater(float(learned.grad.abs().sum()),.1)

    def test_full_selected_position_path_matches_local_kl_and_has_neutral_zero_gradient(self):
        observation=self.spatial_observation();action=action_for(observation,0)
        action['position']=dict(cell=2,offset_x=0,offset_y=511)
        self.neutral_position()
        _,logits,result=self.capture_position(observation,action)
        result[4].sum().backward()
        self.assertLess(float(result[4].abs().max()),3e-6)
        for value in logits:
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertLess(float(value.grad.abs().max()),2e-6)
        for parameter in self.model.position_head.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertLess(float(parameter.grad.abs().max()),2e-6)
        self.model.zero_grad(set_to_none=True)
        with torch.no_grad():
            self.model.position_head.offset_x[-1].bias[:256]=.6
            self.model.position_head.offset_y[-1].bias[256:]=-.9
        _,logits,result=self.capture_position(observation,action)
        counts=(coordinate_support(unequal_quadrant_mask()),
                coordinate_support(unequal_quadrant_mask(),2),offset_masks(unequal_quadrant_mask(),2,0))
        expected=0.
        for value,support in zip(logits,counts):
            legal_indices=torch.tensor(np.asarray(support)>0)
            p=value.softmax(-1)[0,legal_indices]
            q=torch.tensor(np.asarray(support)/np.asarray(support).sum(),dtype=p.dtype)[legal_indices]
            expected=expected-(p*(p.log()-q.log())).sum()
        torch.testing.assert_close(result[4][0],expected,atol=2e-6,rtol=1e-5)
        self.assertLess(float(result[4]),0.)
        (-result[4].sum()).backward()
        self.assertGreater(float(self.model.position_head.offset_x[-1].bias.grad.abs().sum()),.01)
        self.assertGreater(float(self.model.position_head.offset_y[-1].bias.grad.abs().sum()),.01)

    def test_only_selected_candidate_position_regularizer_enters_actor_objective(self):
        observation=self.observation;action=action_for(observation,0,2)
        original=self.model._position_predictions;captured=[]
        def with_sentinel(*args,**kwargs):
            result=original(*args,**kwargs)
            penalty=torch.arange(len(result[4]),dtype=result[4].dtype,requires_grad=True)
            captured.append(penalty)
            return (*result[:4],penalty)
        with patch.object(self.model,'_position_predictions',side_effect=with_sentinel):
            _,_,regularizer=self.model.evaluate_batch([observation],[action])
        regularizer.sum().backward()
        torch.testing.assert_close(captured[0].grad,torch.tensor([1.,0.,0.,0.,0.]),atol=0,rtol=0)
        # Selecting wait must not consume any candidate's position regularizer.
        self.model.zero_grad(set_to_none=True);captured.clear()
        with patch.object(self.model,'_position_predictions',side_effect=with_sentinel):
            _,_,regularizer=self.model.evaluate_batch([observation],[action_for(observation,5,2)])
        regularizer.sum().backward()
        self.assertIsNone(captured[0].grad)

    def test_legacy_and_flat_manifests_roundtrip_without_silent_contract_migration(self):
        legacy=UnifiedParallelPolicy(self.config,probability_contract=LEGACY,
            wait_quantity_encoding='index 1..9 maps to actual 8*2**(index-1) tick features')
        for model,contract,head in ((legacy,LEGACY,ParallelChoiceHead),(self.model,FLAT,FlatChoiceHead)):
            manifest=model.checkpoint_manifest();restored=policy_from_manifest(manifest)
            restored.load_state_dict(model.state_dict(),strict=True)
            self.assertEqual(restored.probability_contract,contract)
            self.assertIsInstance(restored.choice_head,head)
            self.assertEqual(restored.checkpoint_manifest(),manifest)
        self.assertNotIn('probability_contract',legacy.checkpoint_manifest())
        self.assertEqual(self.model.checkpoint_manifest()['probability_contract'],FLAT)
        with self.assertRaises(RuntimeError):legacy.load_state_dict(self.model.state_dict(),strict=True)
        with self.assertRaises(RuntimeError):self.model.load_state_dict(legacy.state_dict(),strict=True)
        for model,wrong in ((legacy,FLAT),(self.model,LEGACY)):
            manifest=model.checkpoint_manifest();manifest['probability_contract']=wrong
            with self.assertRaisesRegex(ValueError,'manifest'):policy_from_manifest(manifest)
        with tempfile.TemporaryDirectory() as directory:
            path=directory+'/legacy.pt';UnifiedGRPOLearner(legacy).save(path)
            with self.assertRaisesRegex(ValueError,'manifest'):UnifiedGRPOLearner(self.model).load(path)


if __name__=='__main__':unittest.main()
