"""No-grid ablation retains entity input and independent legal policy heads."""
import unittest
from unittest.mock import patch
import torch
from torch import nn
from training.unified_run import parse_arguments,build_model
from training.unified_policy import policy_from_manifest
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices,score_outputs

class EntityOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def fresh(self):return build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-entity']))
    def test_topology_and_strict_roundtrip(self):
        model=self.fresh();manifest=model.checkpoint_manifest()
        self.assertFalse(model.config.spatial_branch)
        self.assertEqual(len(model.backbone.encoder.layers),3)
        self.assertIsNone(model.backbone.spatial_encoder)
        self.assertFalse(hasattr(model.backbone,'region_score'))
        self.assertIsInstance(model.backbone.resource_interaction,nn.Identity)
        self.assertIsNone(manifest['grid'])
        self.assertEqual(manifest['branch_transformer_layers'],dict(resource=0,spatial_local=0,spatial_cell_aggregation=0))
        other=policy_from_manifest(manifest);other.load_state_dict(model.state_dict(),strict=True)
        self.assertEqual(other.checkpoint_manifest(),manifest)
        with patch.object(model.backbone,'spatial_compute',side_effect=AssertionError('grid called')):
            memory,valid=model.memory_batch([fixture()])
        self.assertEqual(int(valid.sum()),4)
        self.assertEqual(model.backbone.last_layout['spatial'],0)
    def test_uniform_heads_native_legality_and_replay(self):
        model=self.fresh()
        for phase in ('draft','battle'):
            o=two_choices(phase)
            with torch.no_grad():p=model.parallel_predictions([o])
            torch.testing.assert_close(p['choice'].softmax(-1)[0],torch.tensor([.5,.5]),atol=0,rtol=0)
            torch.testing.assert_close(p['quantity'].softmax(-1)[0],torch.tensor([1.,0,0,0,0]))
            torch.testing.assert_close(p['quantity'].softmax(-1)[1],torch.full((5,),.2))
            for _ in range(3):
                result=model.act_batch([o])[0]
                replay=model.evaluate_batch([o],[result[0]])[0]
                torch.testing.assert_close(replay.detach(),torch.tensor([result[1]]),atol=1e-5,rtol=1e-6)
    def test_coordinate_query_reference_padding_and_gradient(self):
        model=self.fresh();observations=[fixture(),two_choices('battle')]
        memory,valid=model.memory_batch(observations);owners=torch.tensor([1,0])
        actual=model.coarse_position_features(memory,valid,owners)
        cells=torch.arange(2500);xy=torch.stack(((cells%50+.5)/50,(cells//50+.5)/50),-1)
        query=model.position_head.coordinates(xy)[None].expand(2,-1,-1)
        scene=memory.index_select(0,owners)
        attended,_=model.position_head.local_attention(query,scene,scene,key_padding_mask=~valid.index_select(0,owners),need_weights=False)
        reference=model.position_head.local_norm(query+attended)
        torch.testing.assert_close(actual,reference,atol=2e-6,rtol=2e-5)
        actual.square().mean().backward()
        self.assertIsNotNone(model.position_head.local_attention.in_proj_weight.grad)
        self.assertIsNotNone(model.backbone.shared_encoder.numbers[0].weight.grad)
        self.assertIsNotNone(model.backbone.encoder.layers[2].linear1.weight.grad)
    def test_xy_bypass_equals_grid_variant(self):
        direct=self.fresh();grid=build_model(parse_arguments(['--output','unused','--architecture','v3-parallel-global3']))
        grid.backbone.xy.load_state_dict(direct.backbone.xy.state_dict())
        ent=torch.randn(2,128)
        expected,_=grid.backbone.spatial_compute([fixture()],ent,[2])
        actual=direct.backbone.entity_position_bypass([fixture()],ent,[2])
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
