"""Pure numeric input preparation, with content-addressed raw-data caching.

Caches contain only numpy data, never tensors/parameters/learned embeddings.
Keys serialize the full current attribute records, so even in-place edits cannot
reuse stale data. Equal node computations may be shared within one forward; all
root occurrences and parent edge multiplicities are retained for autograd.
"""
from functools import lru_cache
import pickle
import zlib
import hashlib
from typing import NamedTuple
import numpy as np
from coc_battle.entity_schema import KEYS,KINDS,ROLES,STATES,BRANCHES

VALUE_TYPES=('number','boolean','category','vector')
BASE_KEYS=('x','y','level','hp','max_hp','hp_fraction','width','height','velocity_x','velocity_y')
_KINDS={s:i for i,s in enumerate(KINDS)};_ROLES={s:i for i,s in enumerate(ROLES)}
_TYPES={s:i for i,s in enumerate(VALUE_TYPES)};_STATES={s:i for i,s in enumerate(STATES)}
_BRANCHES={s:i for i,s in enumerate(BRANCHES)}

@lru_cache(8192)
def attribute_arrays(blob):
    attributes=pickle.loads(blob)
    ints=[];numbers=[];vectors=[];vector_owners=[];vector_positions=[]
    lookup={a['key']:a for a in attributes}
    base=np.asarray([v for k in BASE_KEYS for v in (
        lookup[k]['value'] if k in lookup and lookup[k]['status']=='known' else 0.,
        float(k in lookup and lookup[k]['status']=='known'))],dtype=np.float32)
    for i,a in enumerate(attributes):
        if KEYS.get(a['key'])!=a['key_id'] or a['key_id']>=1024:raise ValueError('Attribute key identity/capacity mismatch')
        known=a['status']=='known';kind=a['value_type'];value=a['value']
        ints.append((a['key_id'],_TYPES[kind],_STATES[a['status']],_BRANCHES[a['branch']],int(value) if known and kind=='category' else 0))
        numbers.append(value if known and kind in ('number','boolean') else 0.)
        if known and kind=='vector':
            vectors.extend(value);vector_owners.extend([i]*len(value));vector_positions.extend(range(len(value)))
    return (np.asarray(ints,dtype=np.int64).reshape(-1,5),np.asarray(numbers,dtype=np.float32).reshape(-1,1),base,
        np.asarray(vectors,dtype=np.float32).reshape(-1,1),np.asarray(vector_owners,dtype=np.int64),np.asarray(vector_positions,dtype=np.int64))


class NumericNode(NamedTuple):
    type_index:int
    kind:int
    role:int
    blob:bytes
    arrays:tuple
    children:tuple
    digest:bytes=b''


def node_descriptor(node):
    if isinstance(node,FlatNode):
        a,b=node.graph.offsets[node.index:node.index+2]
        return (node.type_index,node.kind,node.role,node.blob,tuple(node.graph.digests[int(i)] for i in node.graph.edges[a:b]))
    return (node.type_index,node.kind,node.role,node.blob,tuple(c.digest for c in node.children))


class AttributeSlice(NamedTuple):
    table:tuple
    index:int

    def unpack(self):
        integers,numeric,base,vectors,vo,vp,offsets,vector_offsets=self.table
        i=self.index;a,b=offsets[i:i+2];c,d=vector_offsets[i:i+2]
        return integers[a:b],numeric[a:b],base[i],vectors[c:d],vo[c:d],vp[c:d]


@lru_cache(8192)
def wire_key(blob):
    # Lossless opaque equality key; not a learned hash bucket. Caching also
    # interns repeated static keys across an episode's trajectory transport.
    return zlib.compress(blob,1)


def numeric_payload(payload):
    """Freeze one observation's actual values before IPC; retain all root slots."""
    if payload.get('numeric_nodes') in (1,2,3,4):return payload
    memo={};active=set();ordered=[]
    def convert(node):
        ident=id(node)
        if ident in active:raise ValueError('Cyclic nested configuration')
        if ident in memo:return memo[ident]
        active.add(ident)
        children=tuple(convert(c) for c in node['configuration'])
        blob=pickle.dumps(node['attributes'],protocol=5)
        result=NumericNode(node['type_index'],_KINDS[node['kind']],_ROLES[node['role']],blob,attribute_arrays(blob),children)
        memo[ident]=result;ordered.append(result);active.remove(ident)
        return result
    result=dict(payload)
    try:
        for field in ('entities','resources','operations'):result[field]=[convert(r) for r in payload[field]]
        result['context']=convert(payload['context'])
    finally:
        convert=None
    chunks=[n.arrays for n in ordered]
    # A handful of contiguous arrays per observation, not thousands of tiny
    # numpy objects for multiprocessing's unpickler to rebuild under the GIL.
    table=(np.concatenate([c[0] for c in chunks]),np.concatenate([c[1] for c in chunks]),np.stack([c[2] for c in chunks]),
        np.concatenate([c[3] for c in chunks]),np.concatenate([c[4] for c in chunks]),np.concatenate([c[5] for c in chunks]),
        np.cumsum([0]+[len(c[0]) for c in chunks]),np.cumsum([0]+[len(c[3]) for c in chunks]))
    rebuilt={}
    for i,n in enumerate(ordered):
        children=tuple(rebuilt[id(c)] for c in n.children);blob=wire_key(n.blob)
        descriptor=(n.type_index,n.kind,n.role,blob,tuple(c.digest for c in children))
        digest=hashlib.sha256(pickle.dumps(descriptor,protocol=5)).digest()
        rebuilt[id(n)]=NumericNode(n.type_index,n.kind,n.role,blob,AttributeSlice(table,i),children,digest)
    for field in ('entities','resources','operations'):result[field]=[rebuilt[id(n)] for n in result[field]]
    result['context']=rebuilt[id(result['context'])];result['numeric_nodes']=3
    return result


def freeze_draft_payload(payload,cache):
    """Same-process snapshots: freeze shared immutable definitions just once.

    Draft adapters create immutable snapshot nodes and share catalog definitions.
    Unlike IPC transport, these nodes need no per-observation contiguous table.
    The cache lives for one sample_plans call and owns its identity keys.
    """
    identity=cache.setdefault('identity',{});content=cache.setdefault('content',{})
    active=set()
    def freeze(raw):
        ident=id(raw);entry=identity.get(ident)
        if entry is not None and entry[0] is raw:return entry[1]
        if ident in active:raise ValueError('Cyclic nested configuration')
        active.add(ident)
        children=tuple(freeze(child) for child in raw['configuration'])
        blob=pickle.dumps(raw['attributes'],protocol=5)
        descriptor=(raw['type_index'],_KINDS[raw['kind']],_ROLES[raw['role']],wire_key(blob),tuple(n.digest for n in children))
        node=content.get(descriptor)
        if node is None:
            digest=hashlib.sha256(pickle.dumps(descriptor,protocol=5)).digest()
            node=NumericNode(*descriptor[:4],attribute_arrays(blob),children,digest)
            content[descriptor]=node
        identity[ident]=(raw,node);active.remove(ident)
        return node
    result=dict(payload)
    try:
        for field in ('entities','resources','operations'):result[field]=[freeze(raw) for raw in payload[field]]
        result['context']=freeze(payload['context'])
    finally:
        freeze=None
    result['numeric_nodes']=3
    return result


def pack_nodes(roots):
    nodes=[];identity={};semantic={};content={};edges=[];levels=[];chunks=[]
    def visit(node,ancestors):
        ident=(id(node.graph),node.index) if isinstance(node,FlatNode) else id(node)
        if ident in ancestors:raise ValueError('Cyclic nested configuration')
        if ident in identity:return identity[ident]
        descriptor=None
        if isinstance(node,(NumericNode,FlatNode)) and node.digest:
            descriptor=node_descriptor(node);previous=content.get(node.digest)
            if previous is not None:
                if previous[0]!=descriptor:raise ValueError('Numeric content digest collision')
                identity[ident]=previous[1]
                return previous[1]
        if isinstance(node,(NumericNode,FlatNode)):
            children=tuple(visit(c,ancestors|{ident}) for c in node.children)
            blob=node.blob;arrays=node.arrays
            key=(node.type_index,node.kind,node.role,blob,children)
        else:
            children=tuple(visit(c,ancestors|{ident}) for c in node['configuration'])
            # Snapshot data, not object address: mutations and IPC copies are safe.
            blob=pickle.dumps(node['attributes'],protocol=5);arrays=attribute_arrays(blob)
            key=(node['type_index'],_KINDS[node['kind']],_ROLES[node['role']],blob,children)
        index=semantic.get(key)
        if index is None:
            if isinstance(arrays,AttributeSlice):arrays=arrays.unpack()
            index=len(nodes);semantic[key]=index;nodes.append(key[:3]);edges.append(children)
            levels.append(0 if not children else 1+max(levels[c] for c in children));chunks.append(arrays)
        identity[ident]=index
        if descriptor is not None:content[node.digest]=(descriptor,index)
        return index
    try:
        root_indices=np.asarray([visit(r,set()) for r in roots],dtype=np.int64)
    finally:
        visit=None
    lengths=np.asarray([len(c[0]) for c in chunks]);offsets=np.cumsum(lengths)-lengths
    integers=np.concatenate([c[0] for c in chunks]);numeric=np.concatenate([c[1] for c in chunks])
    owner=np.repeat(np.arange(len(nodes)),lengths)*3+integers[:,3]
    vector_values=np.concatenate([c[3] for c in chunks]);vi=np.concatenate([c[4]+offset for c,offset in zip(chunks,offsets)])
    vp=np.concatenate([c[5] for c in chunks])
    schedule=[]
    for depth in range(max(levels)+1):
        batch=[i for i,l in enumerate(levels) if l==depth];child=[];parent=[]
        for local,i in enumerate(batch):child.extend(edges[i]);parent.extend([local]*len(edges[i]))
        schedule.append(tuple(np.asarray(a,dtype=np.int64) for a in (batch,child,parent)))
    return dict(nodes=np.asarray(nodes,dtype=np.int64),base=np.stack([c[2] for c in chunks]),integers=integers,numeric=numeric,
        owner=owner,vector_values=vector_values,vector_owners=vi,vector_positions=vp,roots=root_indices,schedule=schedule)


class FlatGraph:
    """Wire format contains arrays, never thousands of reconstructed node records."""
    def __init__(self,meta,blobs,digests,edges,offsets,table):
        self.meta=meta;self.blobs=blobs;self.digests=digests
        self.edges=edges;self.offsets=offsets;self.table=table;self.cache={}

    def __getstate__(self):
        return self.meta,self.blobs,self.digests,self.edges,self.offsets,self.table

    def __setstate__(self,state):
        self.__init__(*state)

    def node(self,index):
        return FlatNode(self,int(index))


class FlatNode:
    __slots__=('graph','index','type_index','kind','role','blob','digest')
    def __init__(self,graph,index):
        self.graph=graph;self.index=index
        self.type_index,self.kind,self.role=graph.meta[index,:3].tolist()
        self.blob=graph.blobs[index];self.digest=graph.digests[index]

    @property
    def arrays(self):return AttributeSlice(self.graph.table,int(self.graph.meta[self.index,3]))
    @property
    def children(self):
        a,b=self.graph.offsets[self.index:self.index+2]
        return tuple(self.graph.node(i) for i in self.graph.edges[a:b])


class FlatRoots:
    def __init__(self,graph,indices):self.graph=graph;self.indices=indices
    def __len__(self):return len(self.indices)
    def __iter__(self):return (self.graph.node(i) for i in self.indices)
    def __getitem__(self,index):
        if isinstance(index,slice):return FlatRoots(self.graph,self.indices[index])
        return self.graph.node(self.indices[index])


def flat_payload(payload):
    if payload.get('numeric_nodes')==4:return payload
    if payload.get('numeric_nodes')!=3:return payload
    ordered=[];known={}
    def visit(n):
        if id(n) not in known:
            for c in n.children:visit(c)
            known[id(n)]=len(ordered);ordered.append(n)
        return known[id(n)]
    try:
        roots={k:np.asarray([visit(n) for n in payload[k]],dtype=np.int64) for k in ('entities','resources','operations')}
        context=visit(payload['context'])
    finally:
        visit=None
    if not all(isinstance(n.arrays,AttributeSlice) for n in ordered):return payload
    table=ordered[0].arrays.table
    if not all(n.arrays.table is table for n in ordered):return payload
    lengths=[len(n.children) for n in ordered]
    graph=FlatGraph(np.asarray([(n.type_index,n.kind,n.role,n.arrays.index) for n in ordered],dtype=np.int64),
        tuple(n.blob for n in ordered),tuple(n.digest for n in ordered),
        np.asarray([known[id(c)] for n in ordered for c in n.children],dtype=np.int64),
        np.cumsum([0]+lengths),table)
    result=dict(payload)
    for key,indices in roots.items():result[key]=FlatRoots(graph,indices)
    result['context']=graph.node(context);result['numeric_nodes']=4
    return result


def replay_payload(payload,memo=None):
    """Restore only unique raw nodes across the batch, never learned outputs."""
    if payload.get('numeric_nodes')!=4:return payload
    if memo is None:memo={}
    graph=payload['entities'].graph
    def restore(i):
        i=int(i);a,b=graph.offsets[i:i+2];meta=graph.meta[i]
        descriptor=(int(meta[0]),int(meta[1]),int(meta[2]),graph.blobs[i],
            tuple(graph.digests[int(j)] for j in graph.edges[a:b]))
        digest=graph.digests[i];previous=memo.get(digest)
        if previous is not None:
            if previous[0]!=descriptor:raise ValueError('Replay content digest collision')
            return previous[1]
        node=NumericNode(*descriptor[:4],AttributeSlice(graph.table,int(meta[3])),
            tuple(restore(j) for j in graph.edges[a:b]),digest)
        memo[digest]=(descriptor,node)
        return node
    result=dict(payload)
    try:
        for key in ('entities','resources','operations'):
            result[key]=[restore(i) for i in payload[key].indices]
        result['context']=restore(payload['context'].index)
    finally:
        restore=None
    result['numeric_nodes']=3
    return result
