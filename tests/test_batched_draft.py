import unittest
import torch
import numpy as np
from copy import deepcopy
from training.curriculum import make_task
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import DraftBuilder,sample_plan,sample_plans

class BatchedDraftTests(unittest.TestCase):
    def test_cached_observations_match_rebuild_and_preserve_prior_steps(self):
        scenario,profile=make_task(budget=8)
        cached=DraftBuilder(scenario,profile);reference=DraftBuilder(scenario,profile,cache_observation=False)
        saved=[]
        for _ in range(6):
            a=cached.observation();b=reference.observation()
            np.testing.assert_array_equal(a['grid'],b['grid']);np.testing.assert_array_equal(a['global'],b['global'])
            self.assertEqual(a['items'],b['items']);self.assertEqual(a['resources'],b['resources'])
            saved.append((a,deepcopy(a)))
            ri=next(i for i,r in enumerate(a['resources']) if r['draft_group']!='finish')
            action=dict(resource=ri,count_index=0);cached.apply(a,action);reference.apply(b,action)
        for a,original in saved:
            self.assertEqual(a['items'],original['items']);self.assertEqual(a['resources'],original['resources'])
            np.testing.assert_array_equal(a['global'],original['global'])
            np.testing.assert_array_equal(a['grid'],original['grid'])

    def test_greedy_plans_and_replay_match_independent_drafts(self):
        torch.set_num_threads(1)
        tasks=[make_task(budget=3),make_task(orientation=1,budget=8,level=2)]
        for recurrent in (False,True):
            torch.manual_seed(17);model=SharedSpatialPolicy(recurrent=recurrent)
            options=dict(greedy=True,minimum_army_fraction=.95)
            expected=[sample_plan(model.draft,*task,**options) for task in tasks]
            actual=sample_plans(model.draft,tasks,cache_features=True,**options)
            for (plan,steps),(want,reference) in zip(actual,expected):
                self.assertEqual(plan,want)
                self.assertEqual([s['action'] for s in steps],[s['action'] for s in reference])
                self.assertEqual([s['terminated'] for s in steps],[s['terminated'] for s in reference])
                for row,ref in zip(steps,reference):
                    self.assertAlmostEqual(row['log_prob'],ref['log_prob'],places=4)
                    self.assertAlmostEqual(row['value'],ref['value'],places=4)
        self.assertEqual(sample_plans(model.draft,[]),[])
