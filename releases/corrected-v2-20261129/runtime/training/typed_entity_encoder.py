"""Differentiable owner-bound set encoding; no simulator or legality calls."""
import math
from collections import OrderedDict
import numpy as np
import torch
from torch import nn
from coc_battle.entity_schema import KEYS, KINDS, ROLES, STATES, BRANCHES, categories

VALUE_TYPES=('number','boolean','category','vector')
BASE_KEYS=('x','y','level','hp','max_hp','hp_fraction','width','height','velocity_x','velocity_y')


class TypedEntityEncoder(nn.Module):
    def __init__(self,type_count,width=64):
        super().__init__()
        self.width=width
        self.types=nn.Embedding(type_count,32,padding_idx=0)
        self.keys=nn.Embedding(1024,32,padding_idx=0)
        self.categories=nn.Embedding(max(2048,len(categories())+1),32,padding_idx=0)
        self.kinds=nn.Embedding(len(KINDS),8)
        self.roles=nn.Embedding(len(ROLES),8)
        self.status=nn.Embedding(len(STATES),8)
        self.value_types=nn.Embedding(len(VALUE_TYPES),8)
        self.vector_positions=nn.Embedding(64,32)
        self.numbers=nn.Sequential(nn.Linear(1,32),nn.SiLU(),nn.Linear(32,32))
        self.attribute=nn.Sequential(nn.Linear(80,128),nn.SiLU(),nn.Linear(128,width),nn.LayerNorm(width))
        self.base=nn.Sequential(nn.Linear(48+2*len(BASE_KEYS),128),nn.SiLU(),nn.Linear(128,width))
        self.branches=nn.ModuleList([nn.Sequential(nn.Linear(width+2,128),nn.SiLU(),nn.Linear(128,width)) for _ in BRANCHES])
        self.child_encoder=nn.Sequential(nn.Linear(width+2,128),nn.SiLU(),nn.Linear(128,width))
        self.attribute_gate=nn.Linear(width,width)
        self.fusion=nn.Sequential(nn.Linear(5*width,128),nn.SiLU(),nn.Linear(128,width))
        self.output_norm=nn.LayerNorm(width)
        if len(KEYS)>=1024:raise ValueError('Attribute embedding capacity exceeded')
        from coc_battle.entity_schema import registry_manifest
        self.register_buffer('registry_digest',torch.tensor(list(bytes.fromhex(registry_manifest()['sha256'])),dtype=torch.uint8))

    def _load_from_state_dict(self,state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs):
        saved=state_dict.get(prefix+'registry_digest')
        if saved is not None and not torch.equal(saved.cpu(),self.registry_digest.cpu()):
            error_msgs.append('Typed registry changed: explicit schema migration required')
        super()._load_from_state_dict(state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs)

    @property
    def device(self):return self.keys.weight.device

    def tensor(self,value,dtype=torch.float32):
        cache=getattr(self,'_training_inputs',None)
        key=(id(value),dtype)
        if cache is not None and key in cache['tensors']:
            return cache['tensors'][key][1]
        result=torch.as_tensor(np.asarray(value),dtype=dtype,device=self.device)
        if cache is not None and cache['tensor_bytes']+result.numel()*result.element_size()<=128*1024**2:
            cache['tensors'][key]=(value,result)
            cache['tensor_bytes']+=result.numel()*result.element_size()
        return result

    def begin_training_inputs(self):
        # Only immutable raw inputs are retained, never activations/autograd graphs.
        self._training_inputs=dict(packed={},tensors={},tensor_bytes=0,hits=0,misses=0)

    def end_training_inputs(self):
        cache=getattr(self,'_training_inputs',None)
        self._training_inputs=None
        if cache is None:return {}
        stats={key:cache[key] for key in ('tensor_bytes','hits','misses')}
        arrays={}
        for _,packed in cache['packed'].values():
            for value in packed.values():
                if isinstance(value,np.ndarray):arrays[id(value)]=value
            for level in packed['schedule']:
                for value in level:arrays[id(value)]=value
        stats['packed_array_bytes']=sum(a.nbytes for a in arrays.values())
        return stats

    def forward(self,roots):
        # Inference-only memoization of pure root computations. Autograd always
        # takes the full differentiable path; parameter mutation/load invalidates
        # all entries. Descriptor equality guards content-hash collisions.
        from .typed_entity_tensorizer import NumericNode,FlatNode
        if roots and not torch.is_grad_enabled() and all(isinstance(n,(NumericNode,FlatNode)) and len(n.digest)==32 for n in roots):
            return self._inference_roots(roots)
        return self._forward_uncached(roots)

    def _inference_roots(self,roots):
        from .typed_entity_tensorizer import node_descriptor
        signature=(tuple((p.data_ptr(),p._version) for p in self.parameters()),torch.backends.cuda.matmul.allow_tf32,torch.get_float32_matmul_precision(),
                   torch.get_autocast_dtype(self.device.type) if torch.is_autocast_enabled(self.device.type) else None)
        capacity=4096
        if getattr(self,'_cache_signature',None)!=signature:
            self._cache_signature=signature;self._root_cache=OrderedDict()
            self._cache_table=self.keys.weight.new_empty(capacity,self.width)
            self._next_cache_slot=0
        cache=self._root_cache;missing=[];known={};hits=[];hit_slots=[];misses=[];miss_indices=[]
        for i,node in enumerate(roots):
            descriptor=node_descriptor(node);entry=cache.get(node.digest)
            if entry is not None:
                if entry[0]!=descriptor:raise ValueError('Inference content digest collision')
                cache.move_to_end(node.digest);hits.append(i);hit_slots.append(entry[1])
            else:
                if node.digest not in known:known[node.digest]=len(missing);missing.append(node)
                elif descriptor!=node_descriptor(missing[known[node.digest]]):raise ValueError('Inference content digest collision')
                misses.append(i);miss_indices.append(known[node.digest])
        fresh=self._forward_uncached(missing)
        # Materialize hits before inserting misses can recycle slots. Cache
        # storage is bounded to 4096*64 scalars and never retains output graphs.
        result=self.keys.weight.new_empty(len(roots),self.width)
        if hits:result.index_copy_(0,self.tensor(hits,torch.long),self._cache_table[self.tensor(hit_slots,torch.long)])
        if misses:result.index_copy_(0,self.tensor(misses,torch.long),fresh[self.tensor(miss_indices,torch.long)])
        retained=missing[-capacity:];slots=[]
        for node in retained:
            if len(cache)>=capacity:_,(_,slot)=cache.popitem(last=False)
            else:slot=self._next_cache_slot;self._next_cache_slot+=1
            cache[node.digest]=(node_descriptor(node),slot);slots.append(slot)
        if slots:self._cache_table.index_copy_(0,self.tensor(slots,torch.long),fresh[-len(slots):])
        return result

    def _forward_uncached(self,roots):
        if not roots:return self.keys.weight.new_zeros((0,self.width))
        from .typed_entity_tensorizer import pack_nodes
        cache=getattr(self,'_training_inputs',None)
        key=tuple(id(root) for root in roots)
        entry=cache['packed'].get(key) if cache is not None else None
        if entry is None:
            packed=pack_nodes(roots)
            if cache is not None:
                cache['packed'][key]=(tuple(roots),packed)
                cache['misses']+=1
        else:
            packed=entry[1];cache['hits']+=1
        n=len(packed['nodes'])
        integers=self.tensor(packed['integers'],torch.long)
        owner=self.tensor(packed['owner'],torch.long)
        pooled=self.keys.weight.new_zeros(n*3,self.width);counts=self.keys.weight.new_zeros(n*3,1)
        if len(integers):
            valid=integers[:,2]==0;cat=integers[:,1]==2
            values=self.numbers(self.tensor(packed['numeric']))
            categorical=self.categories(integers[:,4])
            values=torch.where(cat[:,None],categorical,values)*valid[:,None]
            if len(packed['vector_values']):
                vi=self.tensor(packed['vector_owners'],torch.long)
                vt=self.numbers(self.tensor(packed['vector_values']))*(1+torch.tanh(self.vector_positions(self.tensor(packed['vector_positions'],torch.long))))
                vv=values.new_zeros(len(integers),32).index_add(0,vi,vt)
                vc=values.new_zeros(len(integers),1).index_add(0,vi,torch.ones(len(vi),1,device=self.device))
                values=torch.where((vc>0),vv/vc.clamp_min(1).sqrt(),values)
            tokens=self.attribute(torch.cat((self.keys(integers[:,0]),self.value_types(integers[:,1]),self.status(integers[:,2]),values),-1))
            pooled=pooled.index_add(0,owner,tokens.to(pooled.dtype))
            counts=counts.index_add(0,owner,torch.ones(len(integers),1,device=self.device))
        pooled=pooled/counts.clamp_min(1).sqrt()
        data=torch.cat((pooled,counts.log1p(),(counts>0).to(pooled.dtype)),-1).reshape(n,3,self.width+2)
        branches=[encoder(data[:,i])*(counts.reshape(n,3,1)[:,i]>0) for i,encoder in enumerate(self.branches)]
        node_types=self.tensor(packed['nodes'],torch.long)
        base=self.base(torch.cat((self.types(node_types[:,0]),self.kinds(node_types[:,1]),self.roles(node_types[:,2]),self.tensor(packed['base'])),-1)).float()
        # Make ownership (weapon role / equipment type) interact before pooling.
        # An additive owner embedding alone can cancel when children are summed.
        gate=1+torch.tanh(self.attribute_gate(base))
        branches=[b*gate for b in branches]
        # Process all nodes of equal nesting depth together; no per-node GPU calls.
        outputs=base.new_zeros(n,self.width)
        for batch,child_ids,parents in packed['schedule']:
            ix=self.tensor(batch,torch.long)
            cp=base.new_zeros(len(batch),self.width);cc=base.new_zeros(len(batch),1)
            if len(child_ids):
                pi=self.tensor(parents,torch.long)
                cp=cp.index_add(0,pi,outputs[self.tensor(child_ids,torch.long)])
                cc=cc.index_add(0,pi,torch.ones(len(child_ids),1,device=self.device))
            cp=self.child_encoder(torch.cat((cp/cc.clamp_min(1).sqrt(),cc.log1p(),(cc>0).to(cp.dtype)),-1))*(cc>0)
            fused=self.output_norm(base[ix]+self.fusion(torch.cat((base[ix],*[b[ix] for b in branches],cp),-1)))
            outputs=outputs.index_copy(0,ix,fused)
        return outputs[self.tensor(packed['roots'],torch.long)]

    def pool(self,groups):
        roots=[r for group in groups for r in group];encoded=self(roots)
        output=self.keys.weight.new_zeros(len(groups),self.width)
        if roots:
            owners=self.tensor([i for i,g in enumerate(groups) for _ in g],torch.long)
            output=output.index_add(0,owners,encoded)
            output=output/self.tensor([[max(1,len(g))**.5] for g in groups])
        return output
