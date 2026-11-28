"""Differentiable owner-bound set encoding; no simulator or legality calls."""
import math
import numpy as np
import torch
from torch import nn
from coc_battle.entity_schema import KEYS, KINDS, ROLES, STATES, BRANCHES, categories

VALUE_TYPES=('number','boolean','category','vector')
BASE_KEYS=('x','y','level','hp','max_hp','hp_fraction','width','height','velocity_x','velocity_y')


class TypedEntityEncoder(nn.Module):
    def __init__(self,type_count):
        super().__init__()
        self.types=nn.Embedding(type_count,32,padding_idx=0)
        self.keys=nn.Embedding(1024,32,padding_idx=0)
        self.categories=nn.Embedding(max(2048,len(categories())+1),32,padding_idx=0)
        self.kinds=nn.Embedding(len(KINDS),8)
        self.roles=nn.Embedding(len(ROLES),8)
        self.status=nn.Embedding(len(STATES),8)
        self.value_types=nn.Embedding(len(VALUE_TYPES),8)
        self.vector_positions=nn.Embedding(64,32)
        self.numbers=nn.Sequential(nn.Linear(1,32),nn.SiLU(),nn.Linear(32,32))
        self.attribute=nn.Sequential(nn.Linear(80,128),nn.SiLU(),nn.Linear(128,64),nn.LayerNorm(64))
        self.base=nn.Sequential(nn.Linear(48+2*len(BASE_KEYS),128),nn.SiLU(),nn.Linear(128,64))
        self.branches=nn.ModuleList([nn.Sequential(nn.Linear(66,128),nn.SiLU(),nn.Linear(128,64)) for _ in BRANCHES])
        self.child_encoder=nn.Sequential(nn.Linear(66,128),nn.SiLU(),nn.Linear(128,64))
        self.attribute_gate=nn.Linear(64,64)
        self.fusion=nn.Sequential(nn.Linear(5*64,128),nn.SiLU(),nn.Linear(128,64))
        self.output_norm=nn.LayerNorm(64)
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
        return torch.as_tensor(np.asarray(value),dtype=dtype,device=self.device)

    def forward(self,roots):
        if not roots:return self.keys.weight.new_zeros((0,64))
        # Identity dedup is safe only within this immutable forward payload.
        nodes=[];indices={};edges=[];levels=[]
        def visit(node,ancestors):
            ident=id(node)
            if ident in ancestors:raise ValueError('Cyclic nested configuration')
            if ident in indices:return indices[ident]
            children=[visit(c,ancestors|{ident}) for c in node['configuration']]
            index=len(nodes);indices[ident]=index;nodes.append(node);edges.append(children)
            levels.append(0 if not children else 1+max(levels[c] for c in children))
            return index
        root_indices=[visit(r,set()) for r in roots]
        n=len(nodes)
        attrs=[];owners=[];base=[]
        for i,node in enumerate(nodes):
            base_values={a['key']:a for a in node['attributes']}
            base.append([x for k in BASE_KEYS for x in (
                base_values[k]['value'] if k in base_values and base_values[k]['status']=='known' else 0.,
                float(k in base_values and base_values[k]['status']=='known'))])
            for a in node['attributes']:
                if KEYS.get(a['key'])!=a['key_id']:raise ValueError('Attribute key identity mismatch')
                if a['key_id']>=1024:raise ValueError('Attribute capacity exceeded')
                attrs.append(a);owners.append(3*i+BRANCHES.index(a['branch']))
        pooled=self.keys.weight.new_zeros(n*3,64);counts=self.keys.weight.new_zeros(n*3,1)
        if attrs:
            valid=self.tensor([a['status']=='known' for a in attrs],torch.bool)
            cat=self.tensor([a['value_type']=='category' for a in attrs],torch.bool)
            numeric=self.tensor([[a['value'] if a['status']=='known' and a['value_type'] in ('number','boolean') else 0.] for a in attrs])
            values=self.numbers(numeric)
            categorical=self.categories(self.tensor([int(a['value']) if a['value_type']=='category' and a['status']=='known' else 0 for a in attrs],torch.long))
            values=torch.where(cat[:,None],categorical,values)*valid[:,None]
            vector_values=[];vector_owners=[];vector_positions=[]
            for i,a in enumerate(attrs):
                if a['value_type']=='vector' and a['status']=='known':
                    vector_values.extend([[v] for v in a['value']]);vector_owners.extend([i]*len(a['value']))
                    vector_positions.extend(range(len(a['value'])))
            if vector_values:
                vi=self.tensor(vector_owners,torch.long)
                vt=self.numbers(self.tensor(vector_values))*(1+torch.tanh(self.vector_positions(self.tensor(vector_positions,torch.long))))
                vv=values.new_zeros(len(attrs),32).index_add(0,vi,vt)
                vc=values.new_zeros(len(attrs),1).index_add(0,vi,torch.ones(len(vector_values),1,device=self.device))
                values=torch.where((vc>0),vv/vc.clamp_min(1).sqrt(),values)
            tokens=self.attribute(torch.cat((
                self.keys(self.tensor([a['key_id'] for a in attrs],torch.long)),
                self.value_types(self.tensor([VALUE_TYPES.index(a['value_type']) for a in attrs],torch.long)),
                self.status(self.tensor([STATES.index(a['status']) for a in attrs],torch.long)),values),-1))
            owner=self.tensor(owners,torch.long)
            pooled=pooled.index_add(0,owner,tokens)
            counts=counts.index_add(0,owner,torch.ones(len(attrs),1,device=self.device))
        pooled=pooled/counts.clamp_min(1).sqrt()
        data=torch.cat((pooled,counts.log1p(),(counts>0).to(pooled.dtype)),-1).reshape(n,3,66)
        branches=[encoder(data[:,i])*(counts.reshape(n,3,1)[:,i]>0) for i,encoder in enumerate(self.branches)]
        base=self.base(torch.cat((self.types(self.tensor([r['type_index'] for r in nodes],torch.long)),
            self.kinds(self.tensor([KINDS.index(r['kind']) for r in nodes],torch.long)),
            self.roles(self.tensor([ROLES.index(r['role']) for r in nodes],torch.long)),self.tensor(base)),-1))
        # Make ownership (weapon role / equipment type) interact before pooling.
        # An additive owner embedding alone can cancel when children are summed.
        gate=1+torch.tanh(self.attribute_gate(base))
        branches=[b*gate for b in branches]
        # Process all nodes of equal nesting depth together; no per-node GPU calls.
        outputs=base.new_zeros(n,64)
        for depth in range(max(levels)+1):
            batch=[i for i,l in enumerate(levels) if l==depth];ix=self.tensor(batch,torch.long)
            child_ids=[];parents=[]
            for local,i in enumerate(batch):
                child_ids.extend(edges[i]);parents.extend([local]*len(edges[i]))
            cp=base.new_zeros(len(batch),64);cc=base.new_zeros(len(batch),1)
            if child_ids:
                pi=self.tensor(parents,torch.long)
                cp=cp.index_add(0,pi,outputs[self.tensor(child_ids,torch.long)])
                cc=cc.index_add(0,pi,torch.ones(len(child_ids),1,device=self.device))
            cp=self.child_encoder(torch.cat((cp/cc.clamp_min(1).sqrt(),cc.log1p(),(cc>0).to(cp.dtype)),-1))*(cc>0)
            fused=self.output_norm(base[ix]+self.fusion(torch.cat((base[ix],*[b[ix] for b in branches],cp),-1)))
            outputs=outputs.index_copy(0,ix,fused)
        return outputs[self.tensor(root_indices,torch.long)]

    def pool(self,groups):
        roots=[r for group in groups for r in group];encoded=self(roots)
        output=self.keys.weight.new_zeros(len(groups),64)
        if roots:
            owners=self.tensor([i for i,g in enumerate(groups) for _ in g],torch.long)
            output=output.index_add(0,owners,encoded)
            output=output/self.tensor([[max(1,len(g))**.5] for g in groups])
        return output
