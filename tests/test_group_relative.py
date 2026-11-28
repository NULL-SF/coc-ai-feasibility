import unittest
from copy import deepcopy
import torch
from training.group_relative import group_advantages
from training.shared_learner import SharedPPOLearner
from training.spatial_models import SharedSpatialPolicy
from training.curriculum import make_task
from coc_battle.spatial import SpatialObserver

class GroupRelativeTests(unittest.TestCase):
 def test_scores_and_ties(self):
  a,d=group_advantages([1.,2.,3.]);self.assertAlmostEqual(sum(a),0.);self.assertAlmostEqual(sum(x*x for x in a)/3,1.)
  self.assertEqual(group_advantages([4.,4.])[0],[0.,0.]);self.assertTrue(group_advantages([4.,4.])[1]['zero_variance'])
  for values in [[1.],[1.,float('nan')]]:
   with self.assertRaises(ValueError):group_advantages(values)

 def test_no_critic_and_no_trajectory_length_bias(self):
  torch.set_num_threads(1);torch.manual_seed(17)
  model=SharedSpatialPolicy(recurrent=False);other=deepcopy(model)
  s,p=make_task();obs=SpatialObserver(s,p).build(dict(step=0,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)]),dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
  actions=[model.combat.act(obs) for _ in range(2)]
  batches=[]
  for length in [1,3]:
   entries=[]
   for i,(action,lp,value,_) in enumerate(actions):
    step=dict(observation=obs,action=action,log_prob=lp,value=999.,ticks=8,reward=0.,terminated=True)
    entries.append(dict(version=0,group_advantage=1. if i==0 else -1.,combat=[step]*(length if i==0 else 1)))
   batches.append(entries)
  for m,batch in zip([model,other],batches):
   learner=SharedPPOLearner(m,advantage_method='grpo',entropy=0.,epochs=1,minibatch_episodes=2)
   before=[p.clone() for p in m.combat.value.parameters()];result=learner.update(batch)
   self.assertFalse(result['critic_used']);self.assertGreater(result['parameter_delta_norm'],0)
   self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,m.combat.value.parameters())))
  for a,b in zip(model.parameters(),other.parameters()):
   if a.grad is not None and b.grad is not None:self.assertTrue(torch.allclose(a.grad,b.grad,atol=2e-6,rtol=1e-3))
