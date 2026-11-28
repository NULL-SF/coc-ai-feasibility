"""Conditional map queries agree in acting/replay and backpropagate in both phases."""
import unittest
from copy import deepcopy
import torch
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import DraftBuilder
from training.curriculum import make_task

class ResourceMapAttentionTests(unittest.TestCase):
    def test_scalar_batch_replay_masks_cache_and_head_gradients(self):
        torch.set_num_threads(1);torch.manual_seed(17)
        s,p=make_task(budget=8);a=DraftBuilder(s,p).observation()
        b=deepcopy(a);b['resources']=b['resources'][:1]
        for recurrent in (False,True):
            model=SharedSpatialPolicy(recurrent=recurrent,resource_map_attention=True)
            for head in (model.draft,model.combat):
                scalar=[head.act(o,greedy=True) for o in (a,b)]
                batched=head.act_batch([a,b],greedy=True)
                for x,y in zip(scalar,batched):
                    self.assertEqual(x[0],y[0]);self.assertAlmostEqual(x[1],y[1],places=4)
                if not recurrent:
                    lp,value,entropy=head.evaluate_batch([a,b],[v[0] for v in batched])
                    torch.testing.assert_close(lp,torch.tensor([v[1] for v in batched]),atol=1e-5,rtol=1e-4)
                    loss=lp.mean()+value.mean()+entropy.mean()
                else:
                    lp,value,entropy,_=head.evaluate(a,scalar[0][0]);loss=lp+value+entropy
                model.zero_grad(set_to_none=True);loss.backward()
                self.assertGreater(sum(float(v.grad.abs().sum()) for v in head.resource_map_attention.parameters() if v.grad is not None),0)
                self.assertGreater(sum(float(v.grad.abs().sum()) for v in model.backbone.map_encoder.parameters() if v.grad is not None),0)
            loaded=SharedSpatialPolicy(recurrent=recurrent,resource_map_attention=True);loaded.load_state_dict(model.state_dict(),strict=True)
