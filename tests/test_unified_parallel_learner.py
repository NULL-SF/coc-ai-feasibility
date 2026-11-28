"""Remote replay must preserve the complete GRPO objective and Adam state."""
from copy import deepcopy
import tempfile
import unittest
import torch
from training.unified_learner import UnifiedGRPOLearner
from training.unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
from tests.test_v3_architecture import fixture


class ParallelLearnerTests(unittest.TestCase):
    def test_processes_match_threads_across_updates_and_checkpoint(self):
        torch.set_num_threads(1);torch.manual_seed(24)
        model=UnifiedV3Policy(UnifiedV3Config(encoder_layers=1,decoder_layers=1,recursive_encoder='gated'))
        other=deepcopy(model)
        threaded=UnifiedGRPOLearner(model,epochs=2,devices=['cpu','cpu'])
        remote=UnifiedGRPOLearner(other,epochs=2,devices=['cpu','cpu'],execution='processes')
        self.addCleanup(remote.close)
        for version in range(2):
            episodes=[]
            for i in range(4):
                observation=fixture();steps=[]
                for j in range(1+i%2):
                    action,lp,_,_=model.act(observation,greedy=True)
                    steps.append(dict(observation=observation,action=action,log_prob=lp))
                episodes.append(dict(layout_id='same',version=version,score=float(i),steps=steps))
            threaded.normalize_groups(episodes,4)
            a=threaded.update(deepcopy(episodes));b=remote.update(deepcopy(episodes))
            self.assertEqual(a['total_optimizer_steps'],b['total_optimizer_steps'])
            self.assertEqual(len(b['training_input_cache']),2)
            self.assertLess(b['initial_replay_error'],1e-4)
            self.assertAlmostEqual(a['mean_weighted_loss'],b['mean_weighted_loss'],places=5)
            for (name,p),q in zip(model.named_parameters(),other.parameters()):
                if p.grad is None:self.assertIsNone(q.grad,name)
                else:torch.testing.assert_close(p.grad,q.grad,atol=4e-6,rtol=2e-3,msg=name)
            with torch.no_grad():
                observations=[fixture()];actions=[model.act(observations[0],greedy=True)[0]]
                torch.testing.assert_close(model.evaluate_batch(observations,actions)[0],other.evaluate_batch(observations,actions)[0],atol=2e-4,rtol=2e-4)
        with tempfile.TemporaryDirectory() as d:
            remote.save(d+'/model.pt');remote.load(d+'/model.pt')
            self.assertEqual(remote.total_optimizer_steps,4)
