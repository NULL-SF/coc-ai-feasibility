"""Candidate identity survives scene fusion; business heads stay identical."""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch
import torch
from torch import nn
from coc_battle.unified_actions import leaf
from coc_battle.entity_schema import attr
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices

class CandidateIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def fresh(self,enabled=True):
        args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token']
        if enabled:args.append('--candidate-identity-residual')
        return build_model(parse_arguments(args))
    def test_same_business_head_modules_and_parameter_shapes(self):
        old,new=self.fresh(False),self.fresh()
        for name in ('choice_head','quantity_head','position_head'):
            a,b=getattr(old,name),getattr(new,name)
            self.assertIs(type(a),type(b));self.assertEqual({k:tuple(v.shape) for k,v in a.state_dict().items()},{k:tuple(v.shape) for k,v in b.state_dict().items()})
        self.assertEqual(sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters()),1408)
    def test_shared_initial_weights_exactly_match_control_at_same_seed(self):
        torch.manual_seed(17);old=self.fresh(False)
        torch.manual_seed(17);new=self.fresh()
        for name,value in old.state_dict().items():
            torch.testing.assert_close(value,new.state_dict()[name],atol=0,rtol=0)
    def test_independent_uniform_init_masks_and_cross_batch_replay(self):
        m=self.fresh();observations=[two_choices('draft'),two_choices('battle')]
        with torch.no_grad():p=m.parallel_predictions(observations)
        torch.testing.assert_close(p['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
        q=p['quantity'].softmax(-1)
        for row,maximum in enumerate(p['rows']['arrays']['maximum']):
            torch.testing.assert_close(q[row,:maximum],torch.full((maximum,),1./maximum),atol=1e-7,rtol=1e-6)
            self.assertTrue((q[row,maximum:]==0).all())
        samples=[m.act_batch([o],greedy=True)[0] for o in observations]
        lp=m.evaluate_batch(observations,[x[0] for x in samples])[0]
        torch.testing.assert_close(lp.detach(),torch.tensor([x[1] for x in samples]),atol=1e-5,rtol=1e-6)
    def test_complete_object_details_survive_identical_decoder_contexts_and_train(self):
        class ConstantDecoder(nn.Module):
            def forward(self,tgt,memory,**kwargs):return torch.zeros_like(tgt)
        m=self.fresh();a=two_choices('draft');b=deepcopy(a)
        b['legal_actions'][0]['choices'][-1]['node']['attributes'].append(attr('effect_remaining_ms',1200))
        with patch.object(m,'decoder',ConstantDecoder()):
            x=m.parallel_predictions([a])['contexts'];y=m.parallel_predictions([b])['contexts']
        self.assertGreater((x[0]-x[1]).abs().max().item(),1e-4)
        self.assertGreater((x-y).abs().max().item(),1e-6)
        m.zero_grad(set_to_none=True);y[0,0].backward();enc=m.backbone.shared_encoder
        self.assertGreater(enc.detail_scale.grad.abs().max().item(),0)
        self.assertGreater(enc.basic_types.weight.grad.abs().max().item(),0)
        self.assertGreater(m.backbone.candidate_identity_scale.grad.abs().max().item(),0)
    def test_zero_identity_tokens_wait_only_and_mixed_batches(self):
        m=self.fresh();wait=fixture();wait['legal_actions']=[leaf('wait',maximum=8,quantity=True)]
        observations=[wait,two_choices('battle')]
        samples=m.act_batch(observations,greedy=True);lp=m.evaluate_batch(observations,[x[0] for x in samples])[0]
        self.assertTrue(torch.isfinite(lp).all());torch.testing.assert_close(lp.detach(),torch.tensor([x[1] for x in samples]),atol=1e-5,rtol=1e-6)
        only=m.parallel_predictions([wait]);self.assertTrue(torch.isfinite(only['contexts']).all())
        self.assertEqual(only['rows']['arrays']['identity_tokens'].size,0)
    def test_manifest_restores_exact_architecture_and_old_variant_remains_unchanged(self):
        for enabled in (False,True):
            m=self.fresh(enabled);manifest=m.checkpoint_manifest();restored=policy_from_manifest(manifest);restored.load_state_dict(m.state_dict(),strict=True)
            self.assertEqual(manifest,restored.checkpoint_manifest())
            self.assertEqual('candidate_fusion' in manifest,enabled)
            self.assertEqual('candidate_identity_residual' in manifest['architecture'],enabled)
