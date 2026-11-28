import unittest
import torch
from torch import nn
from tools.probe_resource_interaction import ContextualResourceScore
class ResourceInteractionProbeTests(unittest.TestCase):
 def test_zero_residual_preserves_policy_and_can_learn_interaction(self):
  torch.manual_seed(17);base=nn.Sequential(nn.Linear(384,128),nn.SiLU(),nn.Linear(128,1));head=ContextualResourceScore(base);x=torch.randn(9,384)
  torch.testing.assert_close(head(x),base(x),atol=0,rtol=0)
  optimizer=torch.optim.Adam(head.parameters(),lr=.001)
  loss=torch.nn.functional.cross_entropy(head(x).T,torch.tensor([3]));loss.backward()
  self.assertGreater(float(head.gate.grad.abs()),0)
  optimizer.step();optimizer.zero_grad()
  loss=torch.nn.functional.cross_entropy(head(x).T,torch.tensor([3]));loss.backward()
  self.assertGreater(float(head.state[1].weight.grad.abs().sum()),0)
  self.assertGreater(float(head.candidate[1].weight.grad.abs().sum()),0)
