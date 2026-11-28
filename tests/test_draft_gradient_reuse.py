import copy,unittest
import torch
from training.curriculum import make_task
from training.spatial_draft import DraftBuilder
from training.spatial_models import SharedSpatialPolicy

class DraftGradientReuseTests(unittest.TestCase):
    def test_outputs_gradients_dynamic_inventory_and_distinct_layouts(self):
        torch.set_num_threads(1);torch.manual_seed(17)
        observations=[]
        for shifted in (False,True):
            s,p=make_task(budget=8,shifted=shifted);b=DraftBuilder(s,p)
            for _ in range(5):
                obs=b.observation();observations.append(obs)
                index=next(i for i,r in enumerate(obs['resources']) if r['draft_group']=='army')
                b.apply(obs,dict(resource=index,count_index=0))
        for arch in ('baseline','multiscale','entity-relations','grid-attention','grid-entity-cross','hybrid'):
            with self.subTest(architecture=arch):
                reference=SharedSpatialPolicy(recurrent=False,architecture=arch,public_combat_stats=True,resource_map_attention=True)
                optimized=copy.deepcopy(reference);optimized.backbone.deduplicate_draft=True
                outputs=[]
                for model in (reference,optimized):
                    fused,maps=model.backbone.forward_batch(observations)
                    outputs.append((fused,maps))
                    weights=torch.linspace(.1,1.,len(observations))[:,None]
                    loss=(fused*weights).square().mean()+maps.square().mean()
                    loss.backward()
                for a,b in zip(outputs[0],outputs[1]):torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
                reference_gradients=[];optimized_gradients=[]
                for (name,a),(_,b) in zip(reference.backbone.named_parameters(),optimized.backbone.named_parameters()):
                    self.assertEqual(a.grad is None,b.grad is None,name)
                    if a.grad is not None:
                        reference_gradients.append(a.grad.flatten());optimized_gradients.append(b.grad.flatten())
                ga=torch.cat(reference_gradients);gb=torch.cat(optimized_gradients)
                # Different convolution batch sizes have FP32 accumulation noise.
                self.assertLess(float((ga-gb).abs().max()),1e-4)
                self.assertLess(float((ga-gb).norm()/ga.norm()),5e-4)
                # Reuse is per forward graph; new weights must be encoded anew.
                with torch.no_grad():next(optimized.backbone.map_encoder.parameters()).add_(.01)
                after,_=optimized.backbone.forward_batch(observations)
                self.assertFalse(torch.allclose(after,outputs[1][0]))
