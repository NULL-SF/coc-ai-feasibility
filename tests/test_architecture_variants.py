import unittest
from copy import deepcopy
import torch
from training.curriculum import make_task
from training.spatial_draft import DraftBuilder
from training.spatial_models import SharedSpatialPolicy

class ArchitectureTests(unittest.TestCase):
    def test_joint_gradients_cache_batch_and_empty_entities(self):
        torch.set_num_threads(1)
        scenario,profile=make_task(budget=8)
        original=DraftBuilder(scenario,profile).observation()
        empty=deepcopy(original);empty['entities']=[]
        overlap=deepcopy(original)
        if overlap['entities']:
            overlap['entities']+= [deepcopy(overlap['entities'][0]) for _ in range(24)]
        for name in ('baseline','multiscale','entity-relations','grid-attention','grid-entity-cross','hybrid'):
            with self.subTest(architecture=name):
                torch.manual_seed(17)
                model=SharedSpatialPolicy(recurrent=False,architecture=name)
                observations=[original,empty,overlap]
                fused,maps=model.backbone.forward_batch(observations)
                self.assertTrue(torch.isfinite(fused).all())
                self.assertEqual(tuple(maps.shape),(3,64,50,50))
                with torch.no_grad():
                    cached=model.backbone.encode_static_draft(observations)
                    cf,cm=model.backbone.forward_batch(observations,static_draft=cached)
                    torch.testing.assert_close(cf,fused,atol=1e-5,rtol=1e-4)
                    torch.testing.assert_close(cm,maps,atol=1e-5,rtol=1e-4)
                    for i,o in enumerate(observations):
                        sf,sm=model.backbone(o)
                        torch.testing.assert_close(sf,fused[i:i+1],atol=1e-5,rtol=1e-4)
                        torch.testing.assert_close(sm,maps[i:i+1],atol=1e-5,rtol=1e-4)
                for head in (model.draft,model.combat):
                    model.zero_grad(set_to_none=True)
                    actions=head.act_batch(observations,greedy=True)
                    for o,(action,lp,value,hidden) in zip(observations,actions):
                        self.assertTrue(o['resources'][action['resource']]['count_mask'][action['count_index']])
                    # Actor and critic must both reach the new encoder in each phase.
                    encoded=model.backbone.forward_batch(observations)
                    hidden=encoded[0]
                    loss=head.value(hidden).square().mean()+head.resource_head(torch.cat((hidden,torch.ones(3,128)),1)).mean()
                    loss.backward()
                    gradients=[p.grad for p in model.backbone.parameters() if p.grad is not None]
                    self.assertTrue(gradients)
                    self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                    self.assertGreater(sum(float(g.abs().sum()) for g in gradients),0)
                    for key in ('down2','entity_relations','grid_entity_cross','layers'):
                        relevant=[p.grad for n,p in model.backbone.named_parameters() if key in n]
                        if relevant:self.assertGreater(sum(float(g.abs().sum()) for g in relevant if g is not None),0,key)
