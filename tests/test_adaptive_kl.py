import unittest
from training.shared_learner import SharedPPOLearner
from training.spatial_models import SharedSpatialPolicy

class AdaptiveKLTests(unittest.TestCase):
    def test_reduce_when_kl_excessive_and_only_increase_after_full_update(self):
        learner=SharedPPOLearner(SharedSpatialPolicy(recurrent=False),target_kl=.025,adaptive_kl=True)
        initial=[g['lr'] for g in learner.optimizer.param_groups]
        self.assertEqual(learner.adapt_learning_rates(.1,1,12),.5)
        self.assertEqual([g['lr'] for g in learner.optimizer.param_groups],[x*.5 for x in initial])
        self.assertEqual(learner.adapt_learning_rates(.001,3,12),1.)
        self.assertEqual(learner.adapt_learning_rates(.001,12,12),1.1)
        for _ in range(50):learner.adapt_learning_rates(.1,1,12)
        self.assertEqual([g['lr'] for g in learner.optimizer.param_groups],[x*.01 for x in initial])
        for _ in range(100):learner.adapt_learning_rates(.001,12,12)
        self.assertEqual([g['lr'] for g in learner.optimizer.param_groups],initial)
    def test_default_optimizer_behavior_unchanged(self):
        learner=SharedPPOLearner(SharedSpatialPolicy(recurrent=False),target_kl=.025)
        before=[g['lr'] for g in learner.optimizer.param_groups]
        self.assertEqual(learner.adapt_learning_rates(1.,0,12),1.)
        self.assertEqual([g['lr'] for g in learner.optimizer.param_groups],before)
