import unittest, math
import numpy as np
import torch
from coc_battle.spatial import SpatialObserver,SIZE,native_actions
from training.curriculum import make_task
from training.spatial_models import SpatialActorCritic
from training.learner import advantages

class WaitTests(unittest.TestCase):
 def test_durations_probability_and_replay(self):
  torch.set_num_threads(1);s,p=make_task();ticks=[8*2**i for i in range(9)]
  frame=dict(step=8,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)])
  native=dict(observation_step=8,entities=[],deployment_mask=[1]*(SIZE*SIZE))
  obs=SpatialObserver(s,p,wait_ticks=ticks).build(frame,native)
  waits=[r for r in obs['resources'] if r['kind']=='wait']
  self.assertEqual([r['wait_ticks'] for r in waits],ticks)
  self.assertAlmostEqual(sum(math.exp(r['logit_bias']) for r in waits),1.)
  self.assertEqual(len(set(r['features'][-1] for r in waits)),9)
  model=SpatialActorCritic(recurrent=False)
  for i in range(9):
   action=dict(resource=i,count_index=0)
   self.assertEqual(native_actions(obs,action),[])
   lp,v,en,h=model.evaluate(obs,action)
   batchlp,_,_=model.evaluate_batch([obs],[action])
   self.assertAlmostEqual(float(lp),float(batchlp[0]),places=4)
  # With identical candidate features the priors preserve total WAIT mass.
  baseline=SpatialObserver(s,p).build(frame,native)
  for r in waits:r['features']=[0.]*len(r['features'])
  d,_,_,_=model.distributions(obs);b,_,_,_=model.distributions(baseline)
  self.assertAlmostEqual(float(d.probs[:9].sum()),float(b.probs[0]),places=5)
 def test_elapsed_time_gae(self):
  steps=[dict(value=0,reward=0,ticks=2048,terminated=False),dict(value=0,reward=1,ticks=8,terminated=True)]
  a,_=advantages(steps,gae_lambda=.999)
  self.assertAlmostEqual(a[0],.999**256)
 def test_long_wait_chunks_and_stops_at_terminal(self):
  from training.layout_rollout import advance_policy_interval
  class Env:
   def __init__(self,end):self.frame=dict(step=0,ended=False);self.end=end;self.calls=[]
   def advance(self,n,commands,endpoint_only):
    self.calls.append((n,commands));self.frame['step']=min(self.end,self.frame['step']+n);self.frame['ended']=self.frame['step']==self.end
    return dict(commands=[])
  e=Env(9999);advance_policy_interval(e,2048,[],None)
  self.assertEqual(e.frame['step'],2048);self.assertTrue(all(n<=240 for n,_ in e.calls))
  e=Env(333);advance_policy_interval(e,2048,[],None);self.assertEqual(e.frame['step'],333);self.assertEqual(len(e.calls),2)
  e=Env(1);advance_policy_interval(e,2048,[],None)
  self.assertEqual(e.frame['step'],1);self.assertTrue(e.frame['ended']);self.assertEqual(len(e.calls),1)
