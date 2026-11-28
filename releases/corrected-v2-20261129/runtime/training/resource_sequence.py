"""Experimental coherent resource/count controller over the shared field encoder.

Dynamic-only and initial-context/action-history variants have the same head
shape. The existing combat encoder/memory remains responsible for current-state
features and spatial logits. No simulator rules or legal actions change.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from coc_battle.spatial import KINDS,position_shape
from .spatial_models import resize_position_logits

TOKEN_SIZE=56

def action_token(head,obs,action):
 r=obs['resources'][action['resource']];kind=head._tensor([KINDS.index(r['kind'])],torch.long)
 embedding=head.backbone.type_embeddings([r]);kind_embedding=head.kind_embedding(kind)
 count=embedding.new_zeros(1,4);count[0,action['count_index']]=1
 extent=position_shape(obs)[-1]
 cell=action.get('cell');xy=embedding.new_tensor([[((cell%extent)+.5)/extent,((cell//extent)+.5)/extent] if cell is not None else [0.,0.]])
 return torch.cat((embedding,kind_embedding,count,xy,embedding.new_tensor([[float(cell is not None),1.]])),1)

class ResourceSequenceHead(nn.Module):
 def __init__(self,mode='plan-context'):
  super().__init__();self.mode=mode
  if mode not in ('dynamic-only','plan-context'):raise ValueError(mode)
  self.memory=nn.GRU(256+256+TOKEN_SIZE,128,batch_first=True)
  self.resource_query=nn.Linear(128,128);self.count_delta=nn.Linear(256,4);self.cell_query_delta=nn.Linear(128,64)
  for layer in (self.resource_query,self.count_delta,self.cell_query_delta):nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
 def inputs(self,dynamic,initial,previous):
  if self.mode=='dynamic-only':initial=torch.zeros_like(initial);previous=torch.zeros_like(previous)
  return torch.cat((dynamic,initial,previous),-1)


class ResourceSequenceActor:
 def __init__(self,base,planner,*,greedy=False):self.base=base;self.planner=planner;self.device=base.device;self.greedy=greedy
 @torch.no_grad()
 def act_batch(self,observations,hiddens=None,*,generators=None,greedy=False):
  hiddens=hiddens or [None]*len(observations);fused,maps=self.base.backbone.forward_batch(observations);base_states=[];auxes=[];old_resources=[];values=[];initials=[];previous=[];plan_previous=[]
  for i,(obs,state) in enumerate(zip(observations,hiddens)):
   old_h=state[0] if state else None;r,value,h,aux=self.base.distributions(obs,old_h,encoded=(fused[i:i+1],maps[i:i+1]));base_states.append(h);auxes.append(aux);old_resources.append(r);values.append(value)
   initials.append(state[2] if state else fused[i:i+1]);previous.append(state[3] if state else fused.new_zeros(1,TOKEN_SIZE));plan_previous.append(state[1] if state else fused.new_zeros(1,128))
  inputs=self.planner.inputs(torch.cat(base_states),torch.cat(initials),torch.cat(previous))
  out,_=self.planner.memory(inputs[:,None,:],torch.cat(plan_previous)[None]);plan_states=out[:,0];results=[]
  for i,obs in enumerate(observations):
   hidden=plan_states[i];encoded=auxes[i][1][:,256:];query=self.planner.resource_query(hidden);logits=old_resources[i].logits+(encoded*query).sum(1)/math.sqrt(128)
   resource=Categorical(logits=logits);generator=generators[i] if generators else None
   def pick(dist):return dist.logits.argmax() if self.greedy or greedy else torch.multinomial(dist.probs,1,generator=generator)[0]
   choice=pick(resource);ri=int(choice);old_cell,old_count=self.base.conditional(obs,ri,auxes[i]);r=obs['resources'][ri]
   count_logits=old_count.logits+self.planner.count_delta(torch.cat((hidden,encoded[ri])));count=Categorical(logits=count_logits.masked_fill(~self.base._tensor(r['count_mask'],torch.bool),-1e9));ci=pick(count);action=dict(resource=ri,count_index=int(ci));logp=resource.log_prob(choice)+count.log_prob(ci)
   if old_cell is not None:
    delta=(maps[i]*self.planner.cell_query_delta(hidden)[:,None,None]).sum(0)/math.sqrt(64)
    delta=resize_position_logits(delta,position_shape(obs)).flatten()
    logits=(old_cell.logits+delta).masked_fill(~self.base._tensor(r['position_mask'],torch.bool).flatten(),-1e9);cell=Categorical(logits=logits);xy=pick(cell);action['cell']=int(xy);logp+=cell.log_prob(xy)
   token=action_token(self.base,obs,action);state=(base_states[i],plan_states[i:i+1],initials[i],token)
   results.append((action,float(logp),float(values[i]),state))
  return results
