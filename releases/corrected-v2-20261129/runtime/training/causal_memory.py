"""Streaming causal Transformer memory with per-episode bounded KV tensors.

Cache is policy-local state, never serialized as an observation or reused across
optimizer steps. PPO reconstructs it from episode start; TBPTT detaches at windows.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

class CausalBlock(nn.Module):
    def __init__(self,width=256,heads=4,feedforward=1024):
        super().__init__();self.heads=heads;self.width=width
        self.norm1=nn.LayerNorm(width);self.qkv=nn.Linear(width,3*width)
        self.projection=nn.Linear(width,width);self.norm2=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,feedforward),nn.GELU(),nn.Linear(feedforward,width))

    def rotate(self,x,position):
        half=x.shape[-1]//2
        frequency=torch.exp(torch.arange(half,device=x.device,dtype=x.dtype)*(-math.log(10000)/half))
        angle=position[:,None,None]*frequency[None,None,:]
        a,b=x[...,:half],x[...,half:]
        return torch.cat((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),-1)

    def step(self,x,old_k,old_v,position):
        batch=x.shape[0];heads=self.heads;dim=self.width//heads
        q,k,v=self.qkv(self.norm1(x)).reshape(batch,3,heads,dim).unbind(1)
        q=self.rotate(q,position);k=self.rotate(k,position)
        keys=torch.cat((old_k[:,1:],k.reshape(batch,1,self.width)),1)
        values=torch.cat((old_v[:,1:],v.reshape(batch,1,self.width)),1)
        count=(position+1).clamp_max(keys.shape[1])
        valid=torch.arange(keys.shape[1],device=x.device)[None,:]>=keys.shape[1]-count[:,None]
        attended=F.scaled_dot_product_attention(q[:,:,None,:],
            keys.reshape(batch,-1,heads,dim).transpose(1,2),
            values.reshape(batch,-1,heads,dim).transpose(1,2),
            attn_mask=valid[:,None,None,:],dropout_p=0.).reshape(batch,self.width)
        x=x+self.projection(attended);x=x+self.ff(self.norm2(x))
        return x,keys,values

class CausalTransformerMemory(nn.Module):
    def __init__(self,width=256,layers=2,context=128):
        super().__init__();self.width=width;self.context=context
        self.blocks=nn.ModuleList([CausalBlock(width) for _ in range(layers)])
        self.final_norm=nn.LayerNorm(width)

    def initial_state(self,batch,device,dtype=torch.float32):
        return torch.zeros(batch,1+2*len(self.blocks)*self.context,self.width,device=device,dtype=dtype)

    def step(self,x,state=None):
        if state is None:state=self.initial_state(len(x),x.device,x.dtype)
        expected=(len(x),1+2*len(self.blocks)*self.context,self.width)
        if tuple(state.shape)!=expected:raise ValueError(f'Invalid Transformer cache: {state.shape}, expected {expected}')
        position=state[:,0,0];chunks=[torch.cat(((position+1)[:,None],state[:,0,1:]),1)[:,None,:]]
        for i,block in enumerate(self.blocks):
            offset=1+2*i*self.context
            x,k,v=block.step(x,state[:,offset:offset+self.context],state[:,offset+self.context:offset+2*self.context],position)
            chunks.extend((k,v))
        return self.final_norm(x),torch.cat(chunks,1)
