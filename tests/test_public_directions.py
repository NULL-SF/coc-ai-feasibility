import unittest
import numpy as np
import torch
from training.observation_transport import entity_directions
from training.spatial_models import SharedSpatialPolicy

class PublicDirectionsTest(unittest.TestCase):
    def test_orientation_and_unknown(self):
        a=entity_directions([{}, {'aim_angle':0}, {'aim_angle':90}, {'aim_angle':360}])
        np.testing.assert_allclose(a,[[0,0,0],[0,1,1],[1,0,1],[0,1,1]],atol=1e-6)
        self.assertEqual(entity_directions([]).shape,(0,3))
    def test_optional_adapter_preserves_checkpoint(self):
        torch.manual_seed(1)
        old=SharedSpatialPolicy()
        new=SharedSpatialPolicy(public_directions=True)
        missing,unexpected=new.load_state_dict(old.state_dict(),strict=False)
        self.assertEqual(missing,['backbone.direction_encoder.weight'])
        self.assertFalse(unexpected)
        directions=torch.tensor([[0.,1.,1.],[1.,0.,1.]])
        encoder=new.backbone.direction_encoder
        self.assertTrue(torch.equal(encoder(directions),torch.zeros(2,64)))
        encoder(directions)[0].sum().backward()
        self.assertGreater(encoder.weight.grad.abs().sum().item(),0)
        with torch.no_grad():encoder.weight[:,0]=1
        self.assertFalse(torch.equal(encoder(directions)[0],encoder(directions)[1]))
