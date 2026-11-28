import unittest
import torch
from training.spatial_models import SharedSpatialPolicy
from training.model_initialization import initialize_baseline_residual
from training.curriculum import make_task
from coc_battle.spatial import SpatialObserver

class ResidualInitializationTests(unittest.TestCase):
    def test_architectures_start_with_same_actual_policy(self):
        torch.set_num_threads(1);torch.manual_seed(17)
        baseline=SharedSpatialPolicy();s,p=make_task()
        obs=SpatialObserver(s,p).build(dict(step=0,ended=False,destruction=0,inventory=[dict(data=4000000,count=6,level=1)]),dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
        with torch.no_grad():base,basev,_,baseaux=baseline.combat.distributions(obs);basecell,_=baseline.combat.conditional(obs,1,baseaux)
        for architecture,resource,stats,capacity in [('baseline',False,False,0),('baseline',True,False,0),('grid-attention',False,False,0),('grid-attention',True,False,0),('baseline',True,True,0),('baseline',False,False,88)]:
            with self.subTest(architecture=architecture,resource=resource):
                model=SharedSpatialPolicy(architecture=architecture,resource_map_attention=resource,public_combat_stats=stats,decision_capacity=capacity)
                initialize_baseline_residual(model,baseline.state_dict())
                dist,v,_,aux=model.combat.distributions(obs);cell,_=model.combat.conditional(obs,1,aux)
                torch.testing.assert_close(dist.logits,base.logits,atol=1e-6,rtol=1e-6)
                torch.testing.assert_close(cell.logits,basecell.logits,atol=1e-6,rtol=1e-6)
                torch.testing.assert_close(v,basev,atol=1e-6,rtol=1e-6)
                loss=dist.logits[0]+cell.logits[100];loss.backward()
                self.assertEqual(len(list(model.parameters())),len({id(p) for p in model.parameters()}))
                if capacity:self.assertGreater(float(model.combat.decision_adapter.query.weight.grad.abs().sum()),0)
                if resource:self.assertGreater(float(model.combat.resource_map_attention.out_proj.weight.grad.abs().sum()),0)
                if architecture=='grid-attention':self.assertGreater(float(model.backbone.map_encoder[1].fuse.weight.grad.abs().sum()),0)
    def test_missing_old_weights_are_rejected(self):
        model=SharedSpatialPolicy();weights=model.state_dict();del weights['combat.cell_query.weight']
        with self.assertRaises(ValueError):initialize_baseline_residual(model,weights)
