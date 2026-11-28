"""Learning invariants: terminal handling, elapsed time, masking and feedback."""
from copy import deepcopy
import unittest

import torch
from torch.distributions import Categorical
from coc_battle import build_draft_context
from coc_battle.tensorizer import features, FEATURE_SIZE, ACTION_COUNT, action_mask
from coc_battle.rewards import interval_reward
from training.models import ActorCritic
from training.learner import PPOLearner, advantages
from training.curriculum import make_task


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_terminal_and_truncation_bootstrap_differ(self):
        terminal = [{'reward': .2, 'value': .4, 'ticks': 8, 'terminated': True}]
        truncated = [dict(terminal[0], terminated=False)]
        self.assertAlmostEqual(advantages(terminal, bootstrap=.9)[1][0], .2)
        self.assertAlmostEqual(advantages(truncated, bootstrap=.9)[1][0], 1.1)

    def test_time_scale_and_full_episode_returns(self):
        steps = [{'reward': 0., 'value': 0., 'ticks': 8, 'terminated': False},
                 {'reward': 1., 'value': 0., 'ticks': 8, 'terminated': True}]
        self.assertEqual(advantages(steps, gae_lambda=1)[0], [1., 1.])
        self.assertEqual(advantages(steps)[1], [1., 1.])
        long = deepcopy(steps)
        long[0]['ticks'] = 240
        self.assertLess(advantages(long)[0][0], advantages(steps)[0][0])

    def test_native_interval_rewards_do_not_double_count(self):
        frames = [{'destruction': d} for d in (0, 0, 50, 50, 100)]
        self.assertEqual(sum(interval_reward(a, b) for a,b in zip(frames,frames[1:])), 1)
        with self.assertRaises(ValueError):
            interval_reward({'destruction': 0}, {'destruction': 1000})

    def test_hidden_garrison_not_a_draft_tensor_feature(self):
        scenario, profile = make_task()
        before = features(build_draft_context(scenario, profile))
        changed = deepcopy(scenario)
        changed['defender']['alliance_units'] = [{'id': 4000008, 'lvl': 0, 'cnt': 1}]
        changed['layout']['traps'] = [{'data': 12000000, 'lvl': 0, 'x': 4, 'y': 4}]
        self.assertEqual(before, features(build_draft_context(changed, profile)))
        self.assertEqual(len(before), FEATURE_SIZE)

    def test_exhausted_inventory_forces_wait_and_masks_absent_units(self):
        mask = action_mask({'inventory': [{'data': 4000000, 'count': 1}]})
        self.assertTrue(mask[0])
        self.assertEqual(sum(mask), 5)
        self.assertEqual(action_mask({'inventory': []}), [True]+[False]*(ACTION_COUNT-1))

    def test_ppo_uses_reward_to_increase_better_action_probability(self):
        model = ActorCritic(FEATURE_SIZE, 2)
        learner = PPOLearner(model, learning_rate=.01, epochs=4)
        vector = [0.]*FEATURE_SIZE
        with torch.no_grad():
            logits, values, _ = model(torch.tensor(vector).view(1, 1, -1))
            dist = Categorical(logits=logits[0,0])
            probability_before = float(dist.probs[1])
            trajectories = [
                {'policy_version': 0, 'steps': [{
                    'features': vector, 'mask': [True, True], 'action': action,
                    'log_prob': float(dist.log_prob(torch.tensor(action))), 'value': float(values[0,0]),
                    'ticks': 1, 'reward': float(action), 'terminated': True}]}
                for action in (0,1,0,1,0,1,0,1)]
        update = learner.update(trajectories)
        with torch.no_grad():
            after = Categorical(logits=model(torch.tensor(vector).view(1,1,-1))[0][0,0])
        self.assertGreater(float(after.probs[1]), probability_before)
        self.assertGreater(update['parameter_delta_norm'], 0)
        self.assertGreater(update['gradient_norm'], 0)
        with self.assertRaises(ValueError):
            learner.update(trajectories)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_sampling_and_ppo_update(self):
        for recurrent in (False, True):
            model = ActorCritic(FEATURE_SIZE, 2, recurrent=recurrent).to('cuda:0')
            learner = PPOLearner(model, epochs=1)
            steps = []
            hidden = None
            for index in range(4):
                vector = [index / 4.] * FEATURE_SIZE
                action, logp, value, hidden = model.act(vector, [True, True], hidden)
                steps.append(dict(features=vector, mask=[True, True], action=action,
                                  log_prob=logp, value=value, ticks=8,
                                  reward=float(index == 3), terminated=index == 3))
            update = learner.update([dict(policy_version=0, steps=steps)])
            self.assertGreater(update['parameter_delta_norm'], 0)
            self.assertEqual(next(model.parameters()).device.type, 'cuda')

    def test_recurrent_sequence_matches_stepwise_inference(self):
        model = ActorCritic(FEATURE_SIZE, ACTION_COUNT, recurrent=True)
        x = torch.randn(1, 5, FEATURE_SIZE)
        with torch.no_grad():
            full, _, _ = model(x)
            hidden = None
            separate = []
            for index in range(5):
                logits, _, hidden = model(x[:,index:index+1], hidden)
                separate.append(logits)
        self.assertTrue(torch.allclose(full, torch.cat(separate, dim=1), atol=1e-6))


if __name__ == '__main__':
    unittest.main()
