from copy import deepcopy
import unittest
import numpy as np
import torch
from training.tactical_context import resource_context,FEATURE_NAMES,SIZE
from training.spatial_models import SharedSpatialPolicy
from training.curriculum import make_task
from training.spatial_draft import DraftBuilder

class TacticalContextTests(unittest.TestCase):
    def fixture(self):
        f=np.zeros((3,36),np.float32);f[:2,10]=1;f[:2,21]=1;f[:2,9]=1;f[:2,6]=[.1,.05];f[:2,7]=.2;f[:2,8]=[.5,.25]
        f[2,11]=1;f[2,20]=1;f[2,9]=1;f[2,6]=.2;f[2,7]=.2;f[2,8]=1
        r=dict(kind='ability',type_id=28000000,features=[0.]*12,level=50,source='army')
        return dict(grid=np.zeros((21,50,50),np.float32),entity_arrays=dict(ids=np.array([28000000,28000000,1000011]),types=np.array([1,1,2]),levels=np.array([50,50,1]),positions=np.array([[3,4],[3,4],[10,10]],np.float32),features=f),**{'global':np.array([0,0,.1,.2])},control_age_seconds=2.,items=[dict(kind='troop',source='army',remaining=2,selected=8)],resources=[r,dict(r,kind='wait',type_id=0)])
    def test_counts_hp_scales_and_age_are_explicit_and_permutation_invariant(self):
        o=self.fixture();a=resource_context(o);self.assertEqual(a.shape,(2,SIZE))
        col=lambda n:FEATURE_NAMES.index(n)
        self.assertAlmostEqual(a[0,col('army_remaining_fraction')],.25)
        self.assertAlmostEqual(a[0,col('same_type_count_32')],2/32)
        self.assertAlmostEqual(a[0,col('same_type_hp_min')],.25)
        self.assertAlmostEqual(a[0,col('command_age_8s')],.25)
        other=deepcopy(o)
        for key in other['entity_arrays']:other['entity_arrays'][key]=other['entity_arrays'][key][[2,0,1]]
        np.testing.assert_allclose(a,resource_context(other),atol=1e-7)
        other['entity_arrays']['features'][1,8]=.1
        self.assertNotEqual(float(a[0,col('same_type_hp_min')]),float(resource_context(other)[0,col('same_type_hp_min')]))
    def test_zero_context_head_preserves_existing_model(self):
        torch.set_num_threads(1);s,p=make_task(budget=8);o=DraftBuilder(s,p).observation();base=SharedSpatialPolicy();extra=SharedSpatialPolicy(tactical_context=True)
        missing=extra.load_state_dict(base.state_dict(),strict=False);self.assertTrue(all(k.startswith('combat.tactical_head.') for k in missing.missing_keys))
        a=base.combat.act_batch([o],greedy=True)[0];b=extra.combat.act_batch([o],greedy=True)[0]
        self.assertEqual(a[0],b[0]);self.assertAlmostEqual(a[1],b[1],places=6)
        replay=extra.combat.evaluate(o,b[0]);self.assertAlmostEqual(float(replay[0].detach()),b[1],places=5)

    def test_control_age_tracks_accepted_commands_and_wait_does_not_reset_it(self):
        from coc_battle.spatial import SpatialObserver
        s,p=make_task(budget=8);observer=SpatialObserver(s,p)
        def observe(step):
            frame=dict(step=step,destruction=0,ended=False,inventory=[])
            native=dict(observation_step=step,entities=[],deployment_mask=[1]*2500)
            return observer.build(frame,native)
        self.assertIsNone(observe(0)['control_age_seconds'])
        observer.record([dict(result=0,clock=0,kind='troop',data=4000000)])
        self.assertAlmostEqual(observe(8)['control_age_seconds'],.128)
        observer.record([],dict(kind='wait',resource=0,count_index=0))
        observer.record([dict(result=-1,clock=8,kind='troop',data=4000000)])
        self.assertAlmostEqual(observe(16)['control_age_seconds'],.256)

    def test_categorical_context_head_and_cached_features_match_replay(self):
        from training.tactical_context import resource_category
        self.assertEqual(resource_category(dict(kind='wait',wait_ticks=32)),2)
        self.assertEqual(resource_category(dict(kind='ability')),12)
        with self.assertRaises(ValueError):resource_category(dict(kind='wait',wait_ticks=12))
        torch.set_num_threads(1);s,p=make_task(budget=8);o=DraftBuilder(s,p).observation();model=SharedSpatialPolicy(tactical_context=True,tactical_categories=True)
        with torch.no_grad():model.combat.tactical_head[-1].weight.normal_(0,.1)
        a=model.combat.act_batch([o],greedy=True)[0]
        o['tactical_context_features']=resource_context(o)
        b=model.combat.act_batch([o],greedy=True)[0]
        self.assertEqual(a[0],b[0]);self.assertAlmostEqual(a[1],b[1],places=6)
        replay=model.combat.evaluate(o,b[0]);self.assertAlmostEqual(float(replay[0].detach()),b[1],places=5)
        (-replay[0]).backward();self.assertGreater(float(model.combat.tactical_head[-1].weight.grad.abs().sum()),0)
