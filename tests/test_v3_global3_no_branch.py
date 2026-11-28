"""Branch encoding goes straight to three global layers; old models survive."""
from dataclasses import replace
from copy import deepcopy
import unittest
import torch
from torch import nn
from training.unified_run import parse_arguments,build_model
from training.unified_parallel_policy import UnifiedParallelPolicy
from training.unified_policy import policy_from_manifest
from training.unified_v3_policy import UnifiedV3Config
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices,score_outputs


class IgnoreMaskIdentity(nn.Module):
    def forward(self,value,**kwargs):return value


class GlobalThreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def config(self,interaction=False):
        return UnifiedV3Config(encoder_layers=3,recursive_encoder='gated',spatial_grid_size=10,
            attribute_encoding='typed',spatial_pooling='weighted',frontend_sharing='shared',
            pre_fusion_interaction=interaction)

    def test_cli_topology_and_strict_new_and_old_checkpoint_roundtrip(self):
        args=parse_arguments(['--output','unused','--architecture','v3-parallel-global3'])
        model=build_model(args)
        self.assertEqual((args.tick_unit,args.precision,args.replay_batch_limit),(1,'fp32',32))
        self.assertEqual(len(model.backbone.encoder.layers),3)
        self.assertIsInstance(model.backbone.resource_interaction,nn.Identity)
        self.assertIsInstance(model.backbone.spatial_interaction,nn.Identity)
        self.assertEqual(len(model.backbone.spatial_encoder.transformer.layers),1)
        manifest=model.checkpoint_manifest()
        self.assertEqual(manifest['branch_transformer_layers'],dict(resource=0,spatial_local=0,spatial_cell_aggregation=1))
        self.assertFalse(manifest['architecture']['pre_fusion_interaction'])
        restored=policy_from_manifest(manifest)
        restored.load_state_dict(model.state_dict(),strict=True)
        self.assertEqual(restored.checkpoint_manifest(),manifest)
        old=UnifiedParallelPolicy()
        saved=old.checkpoint_manifest()
        self.assertNotIn('pre_fusion_interaction',saved['architecture'])
        self.assertNotIn('branch_transformer_layers',saved)
        policy_from_manifest(saved).load_state_dict(old.state_dict(),strict=True)

    def test_direct_paths_equal_old_paths_with_attention_removed_including_gradients(self):
        torch.manual_seed(71)
        new=UnifiedParallelPolicy(self.config(False));reference=UnifiedParallelPolicy(self.config(True))
        reference.backbone.resource_interaction=IgnoreMaskIdentity()
        reference.backbone.spatial_interaction=IgnoreMaskIdentity()
        # Nonuniform terminal scores make this check depend on actual features.
        for layer in score_outputs(new).values():
            nn.init.normal_(layer.weight,std=.03)
        reference.load_state_dict(new.state_dict(),strict=True)
        observations=[fixture(),two_choices('draft')]
        with torch.no_grad():
            a,va=new.memory_batch(observations);b,vb=reference.memory_batch(observations)
            torch.testing.assert_close(a,b,atol=0,rtol=0)
            self.assertTrue(torch.equal(va,vb))
            actions=[x[0] for x in new.act_batch(observations,greedy=True)]
        actual,_,ae=new.evaluate_batch(observations,actions)
        expected,_,be=reference.evaluate_batch(observations,actions)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        torch.testing.assert_close(ae,be,atol=0,rtol=0)
        (-actual-.003*ae).mean().backward();(-expected-.003*be).mean().backward()
        for (name,a),(other,b) in zip(new.named_parameters(),reference.named_parameters()):
            self.assertEqual(name,other)
            self.assertEqual(a.grad is None,b.grad is None)
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=0,rtol=0)
        self.assertIsNotNone(new.backbone.encoder.layers[2].linear1.weight.grad)
        self.assertIsNotNone(new.backbone.shared_encoder.numbers[0].weight.grad)
        self.assertEqual(new.backbone.last_layout['spatial'],100)

    def test_uniform_legal_heads_and_raw_spatial_and_resource_inputs_remain(self):
        model=UnifiedParallelPolicy(self.config())
        for phase in ('draft','battle'):
            observation=two_choices(phase)
            with torch.no_grad():pred=model.parallel_predictions([observation])
            torch.testing.assert_close(pred['choice'].softmax(-1)[0],torch.tensor([.5,.5]),atol=0,rtol=0)
            quantity=pred['quantity'].softmax(-1)
            torch.testing.assert_close(quantity[0],torch.tensor([1.,0.,0.,0.,0.]),atol=0,rtol=0)
            torch.testing.assert_close(quantity[1],torch.full((5,),.2),atol=1e-7,rtol=1e-6)
            outputs=model.act_batch([observation]);action=outputs[0][0]
            replay=model.evaluate_batch([observation],[action])[0]
            torch.testing.assert_close(replay.detach(),torch.tensor([outputs[0][1]]),atol=1e-5,rtol=1e-6)
            layout=model.backbone.last_layout
            self.assertEqual(layout['entities'],len(observation['typed_entities']['entities']))
            self.assertEqual(layout['resources'],len(observation['typed_entities']['resources']))
            self.assertEqual(layout['spatial'],100)

    def test_empty_hand_reaches_global_fusion_without_pre_attention(self):
        model=UnifiedParallelPolicy(self.config());observation=fixture()
        observation['typed_entities']['resources']=[]
        memory,valid=model.memory_batch([observation])
        self.assertTrue(torch.isfinite(memory).all())
        self.assertEqual(int(valid.sum()),100+len(observation['typed_entities']['entities'])+1)
