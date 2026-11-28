"""Function-preserving extra decision capacity for an architecture control.

No new observation information, spatial lookup or recurrent state. One adapter
is registered per phase and referenced by both existing output-head wrappers.
"""
import math
import torch
from torch import nn
class DecisionCapacity(nn.Module):
 def __init__(self,width=88):
  super().__init__();self.core=nn.Sequential(nn.Linear(256,width),nn.SiLU(),nn.Linear(width,128),nn.SiLU());self.query=nn.Linear(128,128);self.count=nn.Linear(256,4);self.zero_outputs()
 def zero_outputs(self):
  for layer in (self.query,self.count):nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
 def resource(self,joint):return (self.query(self.core(joint[...,:256]))*joint[...,256:]).sum(-1,keepdim=True)/math.sqrt(128)
 def quantity(self,joint):return self.count(torch.cat((self.core(joint[...,:256]),joint[...,256:]),-1))
class ResourceCapacityHead(nn.Module):
 def __init__(self,base,adapter):super().__init__();self.base=base;object.__setattr__(self,'adapter',adapter)
 def forward(self,joint):return self.base(joint)+self.adapter.resource(joint)
class CountCapacityHead(nn.Module):
 def __init__(self,base,adapter):super().__init__();self.base=base;object.__setattr__(self,'adapter',adapter)
 def forward(self,joint):return self.base(joint)+self.adapter.quantity(joint)
