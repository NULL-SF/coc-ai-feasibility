"""Complete typed objects with direct relation-labelled members.

Only the attributes/configuration collection wrappers are compiled away.
All five attribute slots, values, repeated members, unknown fields, arbitrary
ordered arrays and true nested objects remain available to the encoder.
"""
import torch
import numpy as np
import hashlib
from torch import nn
from coc_battle.entity_schema import type_vocabulary,categories
from .v3_set_encoder import GatedRecursiveEncoder,JsonSet,KeyedObject,OBJECT_SLOTS,TypedObject

ENTITY_FIELDS={'type','kind','role','attributes','configuration'}
ATTRIBUTE_FIELDS={'name','branch','status','value_type','value'}


def compact_objects(roots):
    memo={};active=set()
    def convert(value):
        if not isinstance(value,(dict,list,JsonSet)):return value
        ident=id(value)
        if ident in active:raise ValueError('Cyclic object graph is not JSON')
        if ident in memo:return memo[ident]
        active.add(ident)
        fields=set(value) if isinstance(value,dict) else None
        # Attribute records are already complete atomic inputs. Scalar and
        # ordered-vector payloads go straight to the shared value encoder;
        # there is no need to rebuild their five metadata slots in Python.
        if fields==ATTRIBUTE_FIELDS:
            payload=value['value']
            scalar=not isinstance(payload,(dict,list,JsonSet))
            flat_vector=isinstance(payload,list) and all(not isinstance(v,(dict,list,JsonSet)) for v in payload)
            if scalar or flat_vector:
                active.remove(ident);memo[ident]=value;return value
        entity=(isinstance(value,dict) and fields==ENTITY_FIELDS and
                isinstance(value.get('type'),str) and value['type'].startswith('catalog:') and
                isinstance(value['attributes'],JsonSet) and isinstance(value['configuration'],JsonSet))
        if entity:
            fields=[(key,convert(value[key])) for key in ('type','kind','role')]
            fields.extend((key+'#count',len(value[key].members)) for key in ('attributes','configuration'))
            fields.extend(('attributes',convert(v)) for v in value['attributes'].members)
            fields.extend(('configuration',convert(v)) for v in value['configuration'].members)
            result=KeyedObject(tuple(fields),getattr(value,'basic',None))
        elif isinstance(value,dict):result={k:convert(v) for k,v in value.items()}
        elif isinstance(value,JsonSet):result=JsonSet(tuple(convert(v) for v in value.members))
        else:result=[convert(v) for v in value]
        memo[ident]=result;active.remove(ident);return result
    try:return [convert(root) for root in roots]
    finally:convert=None


def expand_objects(roots):
    """Structural inverse, used to audit completeness before model compression."""
    memo={}
    def convert(value):
        if not isinstance(value,(dict,list,JsonSet,KeyedObject)):return value
        if id(value) in memo:return memo[id(value)]
        if isinstance(value,KeyedObject):
            result={k:convert(v) for k,v in value.fields if k not in ('attributes','configuration','attributes#count','configuration#count')}
            result.update({k:JsonSet(tuple(convert(v) for name,v in value.fields if name==k)) for k in ('attributes','configuration')})
            if value.basic is not None:result=TypedObject(result,value.basic)
        elif isinstance(value,dict):result={k:convert(v) for k,v in value.items()}
        elif isinstance(value,JsonSet):result=JsonSet(tuple(convert(v) for v in value.members))
        else:result=[convert(v) for v in value]
        memo[id(value)]=result;return result
    try:return [convert(root) for root in roots]
    finally:convert=None


class SemanticObjectEncoder(GatedRecursiveEncoder):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not self.typed_attributes:raise ValueError('Semantic objects require complete typed attributes')
        # One slot table and one batched operation for both complete
        # attribute records (five roles) and semantic object relations.
        self.attribute_roles=nn.Parameter(torch.empty(5+len(OBJECT_SLOTS),self.width))
        nn.init.normal_(self.attribute_roles,mean=1.,std=.1)
        self.types=nn.Embedding(8,self.width) # Separate typed-object identity from ordinary JSON objects.
        symbols=set(self.symbol_ids)|ENTITY_FIELDS|{'attributes#count','configuration#count'}|{'catalog:'+str(i) for i in type_vocabulary()}|{'catalog:0'}|set(categories())
        self.symbol_ids={symbol:i for i,symbol in enumerate(sorted(symbols))}
        self.known_symbols=nn.Embedding(len(self.symbol_ids),self.width)
        nn.init.normal_(self.known_symbols.weight,std=.02)

    def pack(self,roots):
        packed=super().pack(compact_objects(roots))
        for step in packed['schedule']:
            if 'object_edges' not in step:continue
            edges=np.concatenate((step['attribute_edges'],step.pop('object_edges')))
            slots=np.concatenate((step['attribute_slots'],step.pop('object_slots')+5))
            order=np.argsort(edges,kind='stable')
            step.update(attribute_edges=edges[order],attribute_slots=slots[order])
        return packed


class ObjectCoreEncoder(SemanticObjectEncoder):
    """Same shared object rule at every depth: direct basics + complete details."""
    include_typed_base=True
    retain_not_applicable=True
    def __init__(self,*args,owner_detail_gate=False,joint_object_fusion=False,**kwargs):
        super().__init__(*args,**kwargs)
        from coc_battle.entity_schema import KINDS,ROLES
        from .typed_entity_tensorizer import BASE_KEYS
        d=self.width
        self.basic_types=nn.Embedding(max(type_vocabulary().values(),default=0)+1,32,padding_idx=0)
        self.basic_kinds=nn.Embedding(len(KINDS),8);self.basic_roles=nn.Embedding(len(ROLES),8)
        self.basic_network=nn.Sequential(nn.Linear(48+2*len(BASE_KEYS),d),nn.SiLU(),nn.Linear(d,d))
        self.basic_norm=nn.LayerNorm(d)
        self.detail_scale=nn.Parameter(torch.full((d,),.1))
        self.owner_detail_gate=None
        if owner_detail_gate:
            # One shared owner-conditioned channel gain at every object depth.
            # Preserve every existing initialization and start at unit gain.
            with torch.random.fork_rng(devices=[]):
                self.owner_detail_gate=nn.Linear(d,d,device='cpu')
                nn.init.zeros_(self.owner_detail_gate.weight)
                nn.init.zeros_(self.owner_detail_gate.bias)
        self.joint_fusion=None
        if joint_object_fusion:
            # Preserve every common initialization and begin with the exact
            # original basic/detail residual, while learning joint features.
            with torch.random.fork_rng(devices=[]):
                self.joint_fusion=nn.Sequential(nn.Linear(2*d,d,device='cpu'),nn.SiLU(),nn.Linear(d,d,device='cpu'))
                nn.init.zeros_(self.joint_fusion[-1].weight)
                nn.init.zeros_(self.joint_fusion[-1].bias)

    def pack(self,roots):
        packed=super().pack(roots)
        if 'basic_ids' not in packed:return packed
        lookup={int(node):i for i,node in enumerate(packed['basic_ids'])}
        for step in packed['schedule']:
            pairs=[(j,lookup[int(node)]) for j,node in enumerate(step['node_ids']) if int(node) in lookup]
            # Contexts/effect objects without meaningful basic fields keep the
            # complete detail vector at full strength, rather than adding a
            # constant basic shortcut and damping their useful information.
            pairs=[(j,i) for j,i in pairs if packed['basic_meta'][i,0]>0 or packed['basic_numeric'][i,1::2].any()]
            if not pairs:continue
            rows=np.asarray([j for j,i in pairs],dtype=np.int64);indices=np.asarray([i for j,i in pairs],dtype=np.int64)
            step.update(basic_rows=rows,basic_meta=packed['basic_meta'][indices],basic_numeric=packed['basic_numeric'][indices])
        return packed

    def _object_details(self,values,step,depth,tensor,fixed):
        return super()._aggregate_values(values,step,depth,tensor,fixed)

    def _aggregate_values(self,values,step,depth,tensor,fixed):
        detail=self._object_details(values,step,depth,tensor,fixed)
        if 'basic_rows' not in step:return detail
        rows,base=self._basic_values(step,depth,tensor,detail.dtype)
        return self._combine_basic(detail,rows,base)

    def _basic_values(self,step,depth,tensor,dtype):
        rows=tensor((depth,'basic-rows'),step['basic_rows'],torch.long)
        meta=tensor((depth,'basic-meta'),step['basic_meta'],torch.long)
        numeric=tensor((depth,'basic-numeric'),step['basic_numeric'],dtype)
        base=self.basic_network(torch.cat((self.basic_types(meta[:,0]),self.basic_kinds(meta[:,1]),self.basic_roles(meta[:,2]),numeric),-1))
        return rows,base

    def _combine_basic(self,detail,rows,base):
        selected=detail.index_select(0,rows)
        if self.owner_detail_gate is not None:
            selected=selected*(1+torch.tanh(self.owner_detail_gate(base)))
        scaled=self.detail_scale*selected
        combined=base+scaled
        if self.joint_fusion is not None:
            combined=combined+self.joint_fusion(torch.cat((base,scaled),-1))
        combined=self.basic_norm(combined)
        return detail.index_copy(0,rows,combined)


class OwnerFieldObjectEncoder(ObjectCoreEncoder):
    """Shared owner-conditioned member gate before complete object pooling.

    Field encodings and the unweighted sum stay complete. A shared object
    query modulates each member's existing gate; there is no pairwise attention.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        with torch.random.fork_rng(devices=[]):
            self.owner_field_query=nn.Linear(self.width,self.width,device='cpu')
            nn.init.zeros_(self.owner_field_query.weight)
            nn.init.zeros_(self.owner_field_query.bias)

    def _aggregate_values(self,values,step,depth,tensor,fixed):
        if 'basic_rows' not in step:return super()._aggregate_values(values,step,depth,tensor,fixed)
        rows,base=self._basic_values(step,depth,tensor,values.dtype)
        queries=values.new_zeros((len(step['node_ids']),self.width)).index_copy(0,rows,self.owner_field_query(base))
        owners=tensor((depth,'member-owners'),step['owners'],torch.long)
        lengths=tensor((depth,'segment-lengths'),lambda:np.asarray(step['sizes'],dtype=np.int64),torch.long)
        counts=tensor((depth,'counts'),lambda:np.asarray(step['sizes'])[:,None],values.dtype)
        total=torch.segment_reduce(values,'sum',lengths=lengths,unsafe=True)
        weights=torch.sigmoid(self.gate(values)+queries.index_select(0,owners))
        gated=torch.segment_reduce(values*weights,'sum',lengths=lengths,unsafe=True)
        scale=fixed((depth,'count-scale'),lambda:counts.clamp_min(1).sqrt())
        log_counts=fixed((depth,'log-counts'),lambda:counts.log1p())
        nonempty=fixed((depth,'nonempty'),lambda:(counts>0).to(values.dtype))
        pooled=self.aggregate(torch.cat((total/scale,gated/scale,log_counts,nonempty),-1))
        detail=pooled+self.types(tensor((depth,'kinds'),step['node_kinds'],torch.long))
        return self._combine_basic(detail,rows,base)


class AttributeRecordEncoder(ObjectCoreEncoder):
    """One shared complete field record encoder at every object depth.

    Name/value features get 32 channels each; the three metadata roles get
    eight each. Every role is projected across all records in one batch.
    Arbitrary nested values still use the full recursive encoder first.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        d=self.width
        # Isolate new-module initialization without changing the seeded start
        # of existing encoders, fusion layers or business heads. Use only the
        # CPU RNG; sampling generators and CUDA RNG state are untouched.
        state=torch.get_rng_state().numpy().tobytes()
        seed=int.from_bytes(hashlib.sha256(b'attribute-record-v1'+state).digest()[:8],'little')%(2**63-1)
        with torch.random.fork_rng(devices=[]):
            generator=torch.Generator(device='cpu').manual_seed(seed)
            torch.set_rng_state(generator.get_state())
            self.record_projections=nn.ModuleList(nn.Linear(d,n) for n in (32,8,8,8,32))
            self.record_network=nn.Sequential(nn.Linear(88,d),nn.SiLU(),nn.Linear(d,d),nn.LayerNorm(d))

    def pack(self,roots):
        packed=super().pack(roots)
        for step in packed['schedule']:
            edges=step['attribute_edges'];slots=step['attribute_slots']
            selected=slots<5
            if not selected.any():continue
            edges=edges[selected];slots=slots[selected]
            rows,inverse,counts=np.unique(step['owners'][edges],return_inverse=True,return_counts=True)
            if not np.all(counts==5):raise ValueError('Incomplete typed attribute record')
            positions=np.empty((len(rows),5),dtype=np.int64);positions[inverse,slots]=edges
            step.update(record_rows=rows.astype(np.int64),record_values=positions)
        return packed

    def _aggregate_values(self,values,step,depth,tensor,fixed):
        result=super()._aggregate_values(values,step,depth,tensor,fixed)
        if 'record_rows' not in step:return result
        records=self._record_values(values,step,depth,tensor)
        rows=tensor((depth,'record-rows'),step['record_rows'],torch.long)
        return result.index_copy(0,rows,records)

    def _record_values(self,values,step,depth,tensor):
        indices=tensor((depth,'record-values'),step['record_values'],torch.long)
        fields=values.index_select(0,indices.flatten()).reshape(-1,5,self.width)
        # The first four roles are strings by the checked record schema.
        # Their kind is constant, so retain their full text features without
        # repeating a common string-kind vector in every metadata channel.
        metadata=fields[:,:4]-self.types.weight[3][None,None]*self.attribute_roles[:4][None]
        fields=torch.cat((metadata,fields[:,4:]),1)
        projected=[projection(fields[:,i]) for i,projection in enumerate(self.record_projections)]
        records=self.record_network(torch.cat(projected,-1))
        # The dedicated schema-aware record network already identifies the
        # record kind; no extra generic object-kind constant is added here.
        return records


class StatusSeparatedObjectEncoder(ObjectCoreEncoder):
    """Complete known and nonknown records use the same shared aggregation.

    Metadata and nested objects stay in the main stream. Unknown, inapplicable
    and future status records retain all five slots in a separate residual.
    """
    status_separated_pooling=True

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.status_detail_scale=nn.Parameter(torch.full((self.width,),.1))

    def _object_details(self,values,step,depth,tensor,fixed):
        if 'status_rows' not in step:return super()._object_details(values,step,depth,tensor,fixed)
        rows=tensor((depth,'status-rows'),step['status_rows'],torch.long)
        edges=tensor((depth,'status-edges'),step['status_edges'],torch.long)
        lengths=tensor((depth,'status-lengths'),step['status_lengths'],torch.long)
        counts=fixed((depth,'status-counts'),lambda:lengths.to(values.dtype)[:,None])
        selected=values.index_select(0,edges)
        total=torch.segment_reduce(selected,'sum',lengths=lengths,unsafe=True)
        gated=torch.segment_reduce(selected*torch.sigmoid(self.gate(selected)),'sum',lengths=lengths,unsafe=True)
        scale=fixed((depth,'status-scale'),lambda:counts.clamp_min(1).sqrt())
        log_counts=fixed((depth,'status-log-counts'),lambda:counts.log1p())
        nonempty=fixed((depth,'status-nonempty'),lambda:(counts>0).to(values.dtype))
        pooled=self.aggregate(torch.cat((total/scale,gated/scale,log_counts,nonempty),-1))*nonempty
        grouped=pooled.reshape(-1,2,self.width)
        kinds=tensor((depth,'status-kinds'),step['node_kinds'][step['status_rows']],torch.long)
        objects=grouped[:,0]+self.status_detail_scale*grouped[:,1]+self.types(kinds)
        if len(step['status_rows'])==len(step['node_ids']):return objects
        detail=super()._object_details(values,step,depth,tensor,fixed)
        return detail.index_copy(0,rows,objects)


class RelationPoolingMixin:
    """Shared fields and group network; retain relation structure until fusion.

    Groups are static/configuration/dynamic/future attributes, child objects,
    and complete identity/count metadata. Every existing typed-object edge
    belongs to exactly one group. Ordinary JSON keeps its generic encoder.
    """
    relation_object_pooling=True

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        d=self.width
        state=torch.get_rng_state().numpy().tobytes()
        seed=int.from_bytes(hashlib.sha256(b'relation-object-pooling-v1'+state).digest()[:8],'little')%(2**63-1)
        with torch.random.fork_rng(devices=[]):
            generator=torch.Generator(device='cpu').manual_seed(seed)
            torch.set_rng_state(generator.get_state())
            self.relation_group=nn.Sequential(nn.Linear(d+2,d),nn.SiLU())
            self.relation_fusion=nn.Sequential(nn.Linear(6*d,d),nn.SiLU(),nn.Linear(d,d),nn.LayerNorm(d))

    def _object_details(self,values,step,depth,tensor,fixed):
        if 'relation_rows' not in step:return super()._object_details(values,step,depth,tensor,fixed)
        rows=tensor((depth,'relation-rows'),step['relation_rows'],torch.long)
        edges=tensor((depth,'relation-edges'),step['relation_edges'],torch.long)
        lengths=tensor((depth,'relation-lengths'),step['relation_lengths'],torch.long)
        counts=fixed((depth,'relation-counts'),lambda:lengths.to(values.dtype)[:,None])
        scale=fixed((depth,'relation-scale'),lambda:counts.clamp_min(1).sqrt())
        log_counts=fixed((depth,'relation-log-counts'),lambda:counts.log1p())
        nonempty=fixed((depth,'relation-nonempty'),lambda:(counts>0).to(values.dtype))
        pooled=torch.segment_reduce(values.index_select(0,edges),'sum',lengths=lengths,unsafe=True)
        # One network for all six groups, all owners, and all object depths.
        groups=self.relation_group(torch.cat((pooled/scale,log_counts,nonempty),-1))*nonempty
        objects=self.relation_fusion(groups.reshape(-1,6*self.width))
        # This explicit object network identifies the object kind itself;
        # basics are added by the shared ObjectCore rule after this method.
        if len(step['relation_rows'])==len(step['node_ids']):return objects
        detail=super()._object_details(values,step,depth,tensor,fixed)
        return detail.index_copy(0,rows,objects)


class RelationObjectEncoder(RelationPoolingMixin,AttributeRecordEncoder):
    """Original complete record frontend with shared relation pooling."""
    def _aggregate_values(self,values,step,depth,tensor,fixed):
        # Dedicated records already consume all five roles. Avoid evaluating
        # a generic aggregate that would immediately be overwritten.
        if 'record_rows' in step and len(step['record_rows'])==len(step['node_ids']):
            return self._record_values(values,step,depth,tensor)
        return super()._aggregate_values(values,step,depth,tensor,fixed)



class RelationCoreObjectEncoder(RelationPoolingMixin,ObjectCoreEncoder):
    """V7 shared field frontend with the same complete relation pooling."""
    pass
