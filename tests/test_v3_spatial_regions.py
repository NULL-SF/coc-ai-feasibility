"""Coarse fusion regions preserve all fine-cell contributions and entities."""
import unittest
import torch
from training.unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
from training.unified_policy import policy_from_manifest
from tests.test_v3_architecture import fixture


class SpatialRegionsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model=UnifiedV3Policy(UnifiedV3Config(recursive_encoder='gated',spatial_grid_size=10))

    def test_every_cell_has_gradient_and_region_assignment_is_exact(self):
        back=self.model.backbone
        x=torch.arange(2500.).reshape(1,2500,1).expand(-1,-1,128).clone().requires_grad_()
        actual=back.reduce_spatial(x)
        expected=torch.nn.functional.avg_pool2d(x.reshape(1,50,50,128).permute(0,3,1,2),5,5)
        torch.testing.assert_close(actual,expected.permute(0,2,3,1).reshape(1,100,128))
        actual.sum().backward()
        torch.testing.assert_close(x.grad,torch.full_like(x,.04))

    def test_entity_branch_unchanged_and_manifest_roundtrip(self):
        fine=UnifiedV3Policy(UnifiedV3Config(recursive_encoder='gated'))
        fine.load_state_dict(self.model.state_dict(),strict=True)
        o=fixture()
        with torch.no_grad():
            roots=o['typed_entities']['entities']
            ent=self.model.backbone.entity_encoder.encode_typed(roots)
            a,s=self.model.backbone.spatial_compute([o],ent,[len(roots)])
            b,t=fine.backbone.spatial_compute([o],ent,[len(roots)])
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        torch.testing.assert_close(s,self.model.backbone.reduce_spatial(t))
        self.assertEqual(s.shape,(1,100,128))
        saved=self.model.checkpoint_manifest()
        self.assertEqual(saved['fusion_grid'],[10,10])
        restored=policy_from_manifest(saved)
        restored.load_state_dict(self.model.state_dict(),strict=True)
        self.assertEqual(restored.config.spatial_grid_size,10)

    def test_real_actions_replay_and_gradients(self):
        o=fixture()
        outputs=self.model.act_batch([o])
        actions=[result[0] for result in outputs]
        lp=torch.tensor([result[1] for result in outputs])
        replay,_,_=self.model.evaluate_batch([o],actions)
        torch.testing.assert_close(lp,replay,atol=1e-5,rtol=1e-5)
        (-replay.mean()).backward()
        self.assertEqual(self.model.backbone.last_layout['spatial'],100)
        self.assertIsNotNone(self.model.backbone.spatial_interaction.layers[0].linear1.weight.grad)
        self.assertIsNotNone(self.model.backbone.entity_encoder.numbers[0].weight.grad)

    def test_fine_action_tiles_keep_full_range_and_distinct_positions(self):
        memory=torch.zeros(1,103,128)
        ids=torch.tensor([[0,1,2499]])
        features=self.model.position_features(memory,ids,torch.tensor([0]))
        self.assertEqual(features.shape,(1,3,128))
        self.assertFalse(torch.equal(features[0,0],features[0,1]))
        o=fixture()
        o['legal_actions']=o['legal_actions'][:1]
        o['legal_actions'][0]['position_mask'][:]=False
        o['legal_actions'][0]['position_mask'][99,99]=True
        output=self.model.act_batch([o])[0]
        self.assertEqual(output[0]['position']['cell'],2499)
        lp,_,_=self.model.evaluate_batch([o],[output[0]])
        self.assertAlmostEqual(float(lp[0].detach()),output[1],places=4)
