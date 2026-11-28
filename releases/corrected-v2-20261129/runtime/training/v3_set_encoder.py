"""Recursive JSON/set encoding with Transformer or gated aggregation.

Objects are unordered; JSON arrays are ordered. JsonSet explicitly marks an
unordered member collection. Frontend branches can share one encoder instance.
Packing deduplicates data; training caches never retain learned activations.
"""
from dataclasses import dataclass
from contextlib import nullcontext
import math
import hashlib
from collections import OrderedDict
import pickle
import zlib
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class JsonSet:
    members: tuple


class TypedObject(dict):
    """Complete semantic fields plus canonical observable base features."""
    __slots__=('basic',)
    def __init__(self,fields,basic):super().__init__(fields);self.basic=tuple(basic)
    def __reduce__(self):return (TypedObject,(dict(self),self.basic))


OBJECT_SLOTS=('type','kind','role','attributes','configuration','attributes#count','configuration#count')


@dataclass(frozen=True)
class KeyedObject:
    # An object can contain repeated named members, retaining relation labels
    # without a separate learned container for each collection.
    fields: tuple
    basic: tuple | None = None


def sinusoidal(values, width):
    """Continuous position features, not a list-position embedding."""
    frequencies=torch.exp(torch.arange(0,width,2,device=values.device,dtype=values.dtype)*(-math.log(10000)/width))
    phase=values[...,None]*frequencies
    return torch.stack((phase.sin(),phase.cos()),-1).flatten(-2)[...,:width]


class SetTransformer(nn.Module):
    """Variable set -> one D-vector; explicit cardinality survives attention."""
    def __init__(self,width=128,heads=4,layers=1,feedforward=512):
        super().__init__();self.width=width
        self.summary=nn.Parameter(torch.zeros(1,width));nn.init.normal_(self.summary,std=.02)
        self.count=nn.Linear(1,width)
        layer=nn.TransformerEncoderLayer(width,heads,feedforward,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(layer,layers,norm=nn.LayerNorm(width),enable_nested_tensor=False)
    def forward(self,groups,*,sizes=None,tensor=None,constant=None):
        # Spatial cells already arrive as a flat tensor. Do not create one
        # Python Tensor view per cell just to concatenate them again here.
        if sizes is None:
            if not groups:return self.summary.new_empty((0,self.width))
            sizes=[len(g) for g in groups]
            flat=torch.cat(groups,0) if sum(sizes) else self.summary.new_empty((0,self.width))
        else:
            flat=groups
            if not len(sizes):return self.summary.new_empty((0,self.width))
        cache_key=('set-pool',tuple(sizes),self.width,self.summary.dtype)
        def input_tensor(name,value,dtype):
            if tensor is not None:return tensor((cache_key,name),value,dtype)
            return torch.as_tensor(value() if callable(value) else value,device=self.summary.device,dtype=dtype)
        def fixed(name,build):
            return constant((cache_key,name),build) if constant is not None else build()
        counts=input_tensor('counts',sizes,self.summary.dtype)
        n=max(sizes);b=len(sizes)
        values=self.summary.new_zeros((b*n,self.width))
        if sum(sizes):
            def destinations():
                offsets=np.cumsum(sizes)-np.asarray(sizes)
                return np.repeat(np.arange(b)*n-offsets,sizes)+np.arange(len(flat))
            destinations=input_tensor('destinations',destinations,torch.long)
            values=values.index_copy(0,destinations,flat)
        summary=self.summary+self.count(fixed('log-counts',lambda:torch.log1p(counts[:,None])))
        x=torch.cat((summary[:,None],values.reshape(b,n,self.width)),1)
        valid=fixed('valid',lambda:torch.arange(x.shape[1],device=x.device)[None] <= counts[:,None])
        return self.transformer(x,src_key_padding_mask=~valid)[:,0]


class RecursiveSetEncoder(nn.Module):
    def __init__(self,width=128,heads=4,layers=1,feedforward=512,max_depth=64,max_nodes=200000):
        super().__init__();self.width=width;self.max_depth=max_depth;self.max_nodes=max_nodes
        self.bytes=nn.Embedding(257,width,padding_idx=0)
        self.text_conv=nn.Conv1d(width,width,3,padding=1)
        self.text_norm=nn.LayerNorm(width)
        self.types=nn.Embedding(7,width) # number, boolean, null, string, object, array, set
        self.numbers=nn.Sequential(nn.Linear(3,width),nn.GELU(),nn.Linear(width,width))
        self.field=nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.LayerNorm(width))
        self.pool=SetTransformer(width,heads,layers,feedforward)
        self.output=nn.LayerNorm(width)
        # Match the v2 input-cache budget per frontend. Full training shards
        # can exceed 32 MiB; eviction there otherwise repacks the same inputs
        # in later PPO passes despite nominally enabled caching.
        self.cache_limit=128*1024**2
        self.feature_cache_capacity=4096
        self._packed=OrderedDict();self._json=OrderedDict();self._stats={}
        self._reset_stats()
        self._tensor_cache=None;self._tensor_bytes=0

    def _reset_stats(self):
        self._stats=dict(pack_hits=0,pack_misses=0,packed_bytes=0,json_bytes=0,
                         tensor_hits=0,inference_hits=0,inference_misses=0)

    def _apply(self,fn,recurse=True):
        result=super()._apply(fn,recurse=recurse)
        self._inference_signature=None
        if hasattr(self,'_features'):self._features.clear()
        if hasattr(self,'_feature_table'):del self._feature_table
        self._tensor_cache=None;self._tensor_bytes=0
        return result

    def _retain(self,cache,key,value,size,counter):
        if size>self.cache_limit:return
        if key in cache:return
        while cache and self._stats[counter]+size>self.cache_limit:
            _,(_,old_size)=cache.popitem(last=False);self._stats[counter]-=old_size
        cache[key]=(value,size);self._stats[counter]+=size

    def begin_training_inputs(self):
        self._packed.clear();self._json.clear();self._reset_stats()
        self._tensor_cache={};self._tensor_bytes=0

    def end_training_inputs(self):
        result=dict(self._stats,tensor_bytes=self._tensor_bytes)
        self._packed.clear();self._json.clear();self._tensor_cache=None;self._tensor_bytes=0
        self._reset_stats()
        return result

    def tensor(self,key,value,dtype=None):
        key=('input',key,dtype,self.device,torch.is_inference_mode_enabled())
        if self._tensor_cache is not None and key in self._tensor_cache:
            self._stats['tensor_hits']+=1;return self._tensor_cache[key]
        if callable(value):value=value()
        result=torch.as_tensor(value,device=self.device,dtype=dtype)
        if self._tensor_cache is not None:
            size=result.numel()*result.element_size()
            if self._tensor_bytes+size<=self.cache_limit:
                self._tensor_cache[key]=result;self._tensor_bytes+=size
        return result

    def constant(self,key,build):
        """Lazily cache a parameter-independent tensor in its original precision."""
        autocast_dtype=torch.get_autocast_dtype(self.device.type) if torch.is_autocast_enabled(self.device.type) else None
        key=('constant',key,self.types.weight.dtype,autocast_dtype,torch.is_inference_mode_enabled())
        if self._tensor_cache is not None and key in self._tensor_cache:
            self._stats['tensor_hits']+=1;return self._tensor_cache[key]
        result=build()
        if not isinstance(result,torch.Tensor) or result.requires_grad:
            raise ValueError('Only parameter-independent tensor constants may be cached')
        if self._tensor_cache is not None:
            size=result.numel()*result.element_size()
            if self._tensor_bytes+size<=self.cache_limit:
                self._tensor_cache[key]=result;self._tensor_bytes+=size
        return result

    def encode_typed(self,roots):
        keys=tuple(getattr(n,'digest',b'') or hashlib.sha256(pickle.dumps(n,protocol=5)).digest() for n in roots)
        return self._encode_cached(roots,keys,lambda nodes:typed_json(nodes,cache=self._json,owner=self))

    def encode_mixed(self,typed_roots,json_roots):
        """Batch all frontend branches without giving up per-root reuse.

        Typed keys match encode_typed so action candidates share inference
        entries with scene resources. Raw JSON keys have a separate namespace.
        During training only immutable input data are cached, never activations.
        """
        keys=tuple(getattr(n,'digest',b'') or hashlib.sha256(pickle.dumps(n,protocol=5)).digest() for n in typed_roots)
        keys+=tuple(('json',hashlib.sha256(pickle.dumps(n,protocol=5)).digest()) for n in json_roots)
        roots=[(True,n) for n in typed_roots]+[(False,n) for n in json_roots]
        def convert(nodes):
            typed=iter(typed_json([n for is_typed,n in nodes if is_typed],cache=self._json,owner=self))
            return [next(typed) if is_typed else n for is_typed,n in nodes]
        return self._encode_cached(roots,keys,convert)

    def _encode_cached(self,roots,keys,convert):
        if not roots:return self.types.weight.new_empty((0,self.width))
        inference=not torch.is_grad_enabled()
        if not inference:
            return self(convert(roots),cache_key=keys)
        signature=(tuple((p.data_ptr(),p._version) for p in self.parameters()),self.training,
                   torch.is_inference_mode_enabled(),torch.backends.cuda.matmul.allow_tf32,
                   torch.backends.cudnn.allow_tf32,torch.get_float32_matmul_precision(),
                   torch.get_autocast_dtype(self.device.type) if torch.is_autocast_enabled(self.device.type) else None)
        if getattr(self,'_inference_signature',None)!=signature:
            self._inference_signature=signature;self._features=OrderedDict()
            self._feature_table=self.types.weight.new_empty((self.feature_cache_capacity,self.width));self._next_slot=0
        cache=self._features;missing=[];missing_keys=[];local={};hits=[];hit_slots=[];misses=[];miss_slots=[]
        for i,(key,root) in enumerate(zip(keys,roots)):
            if key in cache:
                cache.move_to_end(key);hits.append(i);hit_slots.append(cache[key])
            else:
                if key not in local:local[key]=len(missing);missing.append(root);missing_keys.append(key)
                misses.append(i);miss_slots.append(local[key])
        result=self.types.weight.new_empty((len(roots),self.width))
        if hits:
            result.index_copy_(0,torch.tensor(hits,device=self.device),self._feature_table[torch.tensor(hit_slots,device=self.device)])
        self._stats['inference_hits']+=len(hits);self._stats['inference_misses']+=len(missing)
        if missing:
            fresh=self(convert(missing),cache_key=tuple(missing_keys))
            result.index_copy_(0,torch.tensor(misses,device=self.device),fresh[torch.tensor(miss_slots,device=self.device)])
            slots=[]
            for key in missing_keys[-self.feature_cache_capacity:]:
                if len(cache)>=self.feature_cache_capacity:_,slot=cache.popitem(last=False)
                else:slot=self._next_slot;self._next_slot+=1
                cache[key]=slot;slots.append(slot)
            self._feature_table.index_copy_(0,torch.tensor(slots,device=self.device),fresh[-len(slots):])
        return result

    @property
    def device(self):return self.types.weight.device
    def strings(self,strings):
        if not strings:return self.types.weight.new_empty((0,self.width))
        encoded=[list(s.encode('utf-8')) for s in strings];n=max(1,max(map(len,encoded)))
        data=np.zeros((len(strings),n),dtype=np.int64)
        for i,bs in enumerate(encoded):
            if bs:data[i,:len(bs)]=np.asarray(bs)+1
        data=torch.as_tensor(data,device=self.device)
        valid=data!=0
        # Ordered UTF-8 encoding only for field names/string VALUES, never JSON text.
        x=self.bytes(data);position=sinusoidal(torch.arange(n,device=self.device,dtype=x.dtype),self.width)
        x=(x+position)*valid[...,None]
        x=torch.nn.functional.gelu(self.text_conv(x.transpose(1,2)).transpose(1,2))*valid[...,None]
        return self.text_norm(x.sum(1)/valid.sum(1).clamp_min(1)[:,None].sqrt())

    def pack(self,roots):
        nodes=[];levels=[];memo={};active=set();symbols={};leaves={};containers={};basics={}
        def symbol(s):
            if s not in symbols:symbols[s]=len(symbols)
            return symbols[s]
        def visit(value,depth):
            if depth>self.max_depth:raise ValueError('JSON nesting exceeds explicit encoder limit')
            container=isinstance(value,(dict,list,JsonSet,KeyedObject))
            if container:
                identity=id(value)
                if identity in active:raise ValueError('Cyclic object graph is not JSON')
                if identity in memo:
                    index=memo[identity]
                    if depth+levels[index]>self.max_depth:
                        raise ValueError('JSON nesting exceeds explicit encoder limit')
                    return index
                active.add(identity)
                if isinstance(value,(dict,KeyedObject)):
                    keys=(k for k,v in value.fields) if isinstance(value,KeyedObject) else value
                    if any(not isinstance(k,str) for k in keys):raise TypeError('JSON object keys must be strings')
                    slots=('name','branch','status','value_type','value')
                    typed=(isinstance(value,dict) and getattr(self,'typed_attributes',False) and set(value)==set(slots)
                           and all(isinstance(value[k],str) for k in slots[:-1]))
                    items=() if typed else (value.fields if isinstance(value,KeyedObject) else sorted(value.items()))
                    # Fixed typed-attribute slots carry the same five values,
                    # without five generic key/value MLPs per attribute.
                    kind=7 if isinstance(value,KeyedObject) else 4
                    if typed:edges=[(-2-i,visit(value[k],depth+1),-1) for i,k in enumerate(slots)]
                    elif isinstance(value,KeyedObject):edges=[(-7-OBJECT_SLOTS.index(k),visit(v,depth+1),-1) for k,v in items]
                    else:edges=[(symbol(k),visit(v,depth+1),-1) for k,v in items]
                else:
                    kind=6 if isinstance(value,JsonSet) else 5
                    values=value.members if kind==6 else value
                    edges=[(-1,visit(v,depth+1),-1 if kind==6 else i) for i,v in enumerate(values)]
                active.remove(identity);payload=edges;level=1+max((levels[c] for _,c,_ in edges),default=-1)
                descriptor=(kind,tuple(edges))
                if isinstance(value,KeyedObject) and value.basic is not None:descriptor+=(value.basic,)
                if descriptor in containers:
                    memo[id(value)]=containers[descriptor]
                    return containers[descriptor]
            else:
                if value is None:kind=2;payload=0
                elif isinstance(value,bool):kind=1;payload=int(value)
                elif isinstance(value,(int,float)):
                    if not math.isfinite(value):raise ValueError('Nonfinite JSON number')
                    kind=0;payload=float(value)
                elif isinstance(value,str):kind=3;payload=symbol(value)
                else:raise TypeError('Unsupported JSON value: '+type(value).__name__)
                key=(kind,payload)
                if key in leaves:return leaves[key]
                level=0
            index=len(nodes)
            if index>=self.max_nodes:raise ValueError('JSON node count exceeds explicit encoder limit')
            nodes.append((kind,payload));levels.append(level)
            if isinstance(value,KeyedObject) and value.basic is not None:basics[index]=value.basic
            if container:memo[id(value)]=index;containers[descriptor]=index
            else:leaves[(kind,payload)]=index
            return index
        try:
            indices=[visit(r,0) for r in roots]
        finally:
            # Recursive closures otherwise retain their own cell and all
            # temporary graph dictionaries until a cyclic-GC pass.
            visit=None
        leaf_ids=[i for i,(kind,_) in enumerate(nodes) if kind<4]
        kinds=np.asarray([nodes[i][0] for i in leaf_ids],dtype=np.int64)
        values=[nodes[i][1] for i in leaf_ids]
        numeric=[v if nodes[i][0] in (0,1) else 0 for i,v in zip(leaf_ids,values)]
        features=np.asarray([[math.copysign(math.log1p(abs(v)),v),v/(1+abs(v)),float(v==0)] for v in numeric],dtype=np.float32).reshape(-1,3)
        strings=[i for i,k in enumerate(kinds) if k==3]
        string_values=[int(values[j]) for j in strings]
        known=getattr(self,'symbol_ids',{})
        byte_rows=[i for s,i in symbols.items() if s not in known]
        known_rows=[i for s,i in symbols.items() if s in known]
        text=[list(s.encode('utf-8')) for s in symbols if s not in known]
        text_data=np.zeros((len(text),max(1,max(map(len,text),default=0))),dtype=np.int64)
        for i,bs in enumerate(text):
            if bs:text_data[i,:len(bs)]=np.asarray(bs)+1
        schedule=[]
        for depth in range(max(levels)+1):
            batch=[i for i,(kind,_) in enumerate(nodes) if kind>=4 and levels[i]==depth]
            if not batch:continue
            children=[];keys=[];positions=[];sizes=[]
            for i in batch:
                sizes.append(len(nodes[i][1]))
                for key,child,position in nodes[i][1]:children.append(child);keys.append(key);positions.append(position)
            keyed=[i for i,k in enumerate(keys) if k>=0];ordered=[i for i,p in enumerate(positions) if p>=0]
            buckets={}
            for j,size in enumerate(sizes):buckets.setdefault(max(1,size).bit_length(),[]).append(j)
            schedule.append(dict(children=np.asarray(children,dtype=np.int64),keyed=np.asarray(keyed,dtype=np.int64),
                keys=np.asarray([keys[i] for i in keyed],dtype=np.int64),ordered=np.asarray(ordered,dtype=np.int64),
                positions=np.asarray([positions[i] for i in ordered],dtype=np.float32),sizes=sizes,
                buckets=[(js,np.asarray([batch[j] for j in js],dtype=np.int64),np.asarray([nodes[batch[j]][0] for j in js],dtype=np.int64)) for js in buckets.values()]))
            if getattr(self,'typed_attributes',False):
                attribute_edges=[i for i,k in enumerate(keys) if -6<=k<=-2]
                schedule[-1].update(attribute_edges=np.asarray(attribute_edges,dtype=np.int64),
                                    attribute_slots=np.asarray([-keys[i]-2 for i in attribute_edges],dtype=np.int64))
                object_edges=[i for i,k in enumerate(keys) if k<=-7]
                if object_edges:
                    schedule[-1].update(object_edges=np.asarray(object_edges,dtype=np.int64),
                        object_slots=np.asarray([-keys[i]-7 for i in object_edges],dtype=np.int64))
            if getattr(self,'relation_object_pooling',False):
                # Typed-object members have six explicit relation groups.
                # Compile a partition of the same edges, not a second graph.
                # All indexing is cached with the immutable packed inputs.
                relation_rows=[];relation_edges=[];relation_lengths=[];offset=0
                branches={symbols[s]:i for i,s in enumerate(('static','configuration','dynamic')) if s in symbols}
                for row,node in enumerate(batch):
                    if nodes[node][0]==7:
                        groups=[[] for _ in range(6)]
                        for local,(key,child,_) in enumerate(nodes[node][1]):
                            group=5
                            if key==-7-OBJECT_SLOTS.index('attributes'):
                                group=3 # Full fallback for unknown/future branches.
                                if nodes[child][0]==4:
                                    for field,value,_ in nodes[child][1]:
                                        if field==-3 and nodes[value][0]==3:
                                            group=branches.get(nodes[value][1],3);break
                            elif key==-7-OBJECT_SLOTS.index('configuration'):group=4
                            groups[group].append(offset+local)
                        relation_rows.append(row)
                        for group in groups:
                            relation_edges.extend(group);relation_lengths.append(len(group))
                    offset+=len(nodes[node][1])
                if relation_rows:
                    schedule[-1].update(relation_rows=np.asarray(relation_rows,dtype=np.int64),
                        relation_edges=np.asarray(relation_edges,dtype=np.int64),
                        relation_lengths=np.asarray(relation_lengths,dtype=np.int64))
            if getattr(self,'status_separated_pooling',False):
                status_rows=[];status_edges=[];status_lengths=[];offset=0
                known_status=symbols.get('known')
                for row,node in enumerate(batch):
                    if nodes[node][0]==7:
                        groups=[[],[]]
                        for local,(key,child,_) in enumerate(nodes[node][1]):
                            group=0
                            if key==-7-OBJECT_SLOTS.index('attributes'):
                                group=1
                                if nodes[child][0]==4:
                                    for field,value,_ in nodes[child][1]:
                                        if field==-4 and nodes[value][0]==3:
                                            group=int(nodes[value][1]!=known_status);break
                            groups[group].append(offset+local)
                        status_rows.append(row)
                        for group in groups:
                            status_edges.extend(group);status_lengths.append(len(group))
                    offset+=len(nodes[node][1])
                if status_rows:
                    schedule[-1].update(status_rows=np.asarray(status_rows,dtype=np.int64),
                        status_edges=np.asarray(status_edges,dtype=np.int64),
                        status_lengths=np.asarray(status_lengths,dtype=np.int64))
        result=dict(node_count=len(nodes),leaf_ids=np.asarray(leaf_ids,dtype=np.int64),kinds=kinds,features=features,
                    strings=np.asarray(strings,dtype=np.int64),string_values=np.asarray(string_values,dtype=np.int64),
                    text_data=text_data,indices=np.asarray(indices,dtype=np.int64),schedule=schedule)
        if basics:
            result.update(basic_ids=np.asarray(list(basics),dtype=np.int64),
                basic_meta=np.asarray([v[:3] for v in basics.values()],dtype=np.int64),
                basic_numeric=np.asarray([v[3:] for v in basics.values()],dtype=np.float32))
        if getattr(self,'typed_attributes',False):
            result.update(symbol_count=len(symbols),byte_symbol_rows=np.asarray(byte_rows,dtype=np.int64),
                          known_symbol_rows=np.asarray(known_rows,dtype=np.int64),
                          known_symbol_ids=np.asarray([known[s] for s in symbols if s in known],dtype=np.int64))
        return result

    def _prepare_forward(self,roots,cache_key):
        entry=self._packed.get(cache_key) if cache_key is not None else None
        packed=entry[0] if entry is not None else None
        if packed is None:
            self._stats['pack_misses']+=1;packed=self.pack(roots)
            if cache_key is not None:
                size=len(pickle.dumps(packed,protocol=5))
                self._retain(self._packed,cache_key,packed,size,'packed_bytes')
        else:self._stats['pack_hits']+=1
        def tensor(name,value,dtype=None):
            if cache_key is None:return torch.as_tensor(value() if callable(value) else value,device=self.device,dtype=dtype)
            return self.tensor((cache_key,name),value,dtype)
        def fixed(name,build):
            return self.constant((cache_key,name),build) if cache_key is not None else build()
        return packed,tensor,fixed

    def _encode_leaves(self,packed,tensor,fixed):
        text=tensor('text',packed['text_data'],torch.long)
        if len(text):
            valid=fixed('text-valid',lambda:text!=0);x=self.bytes(text)
            position=fixed('text-position',lambda:sinusoidal(torch.arange(text.shape[1],device=self.device,dtype=x.dtype),self.width))
            x=(x+position)*valid[...,None]
            x=torch.nn.functional.gelu(self.text_conv(x.transpose(1,2)).transpose(1,2))*valid[...,None]
            scale=fixed('text-scale',lambda:valid.sum(1).clamp_min(1)[:,None].sqrt())
            symbols=self.text_norm(x.sum(1)/scale)
        else:symbols=self.types.weight.new_empty((0,self.width))
        if getattr(self,'typed_attributes',False):
            all_symbols=self.types.weight.new_zeros((packed['symbol_count'],self.width))
            if len(packed['byte_symbol_rows']):
                all_symbols=all_symbols.index_copy(0,tensor('byte_symbol_rows',packed['byte_symbol_rows'],torch.long),symbols.to(all_symbols.dtype))
            if len(packed['known_symbol_rows']):
                known=self.text_norm(self.known_symbols(tensor('known_symbol_ids',packed['known_symbol_ids'],torch.long)))
                all_symbols=all_symbols.index_copy(0,tensor('known_symbol_rows',packed['known_symbol_rows'],torch.long),known.to(all_symbols.dtype))
            symbols=all_symbols
        encoded=self.types.weight.new_empty((0,self.width))
        if len(packed['leaf_ids']):
            kinds=tensor('kinds',packed['kinds'],torch.long)
            features=tensor('features',packed['features'],self.types.weight.dtype)
            encoded=self.types(kinds)+self.numbers(features)*(kinds<2)[:,None]
            if len(packed['strings']):
                encoded=encoded.index_add(0,tensor('strings',packed['strings'],torch.long),symbols.index_select(0,tensor('string_values',packed['string_values'],torch.long)).to(encoded.dtype))
        return encoded,symbols

    def _encode_edges(self,values,symbols,step,depth,tensor,fixed):
        if len(step['keyed']):
            ix=tensor((depth,'keyed'),step['keyed'],torch.long);ks=tensor((depth,'keys'),step['keys'],torch.long)
            values=values.index_copy(0,ix,self.field(torch.cat((symbols.index_select(0,ks),values.index_select(0,ix)),-1)).to(values.dtype))
        if len(step.get('attribute_edges',())):
            ix=tensor((depth,'attribute_edges'),step['attribute_edges'],torch.long)
            slots=tensor((depth,'attribute_slots'),step['attribute_slots'],torch.long)
            values=values.index_copy(0,ix,values.index_select(0,ix)*self.attribute_roles.index_select(0,slots).to(values.dtype))
        if len(step['ordered']):
            ix=tensor((depth,'ordered'),step['ordered'],torch.long);ps=tensor((depth,'positions'),step['positions'],values.dtype)
            position=fixed((depth,'ordered-position'),lambda:sinusoidal(ps,self.width))
            values=values.index_add(0,ix,position)
        return values

    def forward(self,roots,*,cache_key=None):
        if not roots:return self.types.weight.new_empty((0,self.width))
        packed,tensor,fixed=self._prepare_forward(roots,cache_key)
        encoded,symbols=self._encode_leaves(packed,tensor,fixed)
        outputs=self.types.weight.new_zeros((packed['node_count'],self.width))
        if len(packed['leaf_ids']):
            outputs=outputs.index_copy(0,tensor('leaves',packed['leaf_ids'],torch.long),encoded)
        for depth,step in enumerate(packed['schedule']):
            # These are row gathers, not general multidimensional indexing.
            # index_select retains repeated child edges and their gradients.
            values=outputs.index_select(0,tensor((depth,'children'),step['children'],torch.long))
            values=self._encode_edges(values,symbols,step,depth,tensor,fixed)
            outputs=self.container_step(outputs,values,step,depth,tensor)
        return self.output(outputs.index_select(0,tensor('roots',packed['indices'],torch.long)))

    def container_step(self,outputs,values,step,depth,tensor):
        groups=list(torch.split(values,step['sizes']))
        for bi,(js,nodeids,kinds) in enumerate(step['buckets']):
            out=self.pool([groups[j] for j in js])+self.types(tensor((depth,bi,'node-kind'),kinds,torch.long))
            outputs=outputs.index_copy(0,tensor((depth,bi,'node-ids'),nodeids,torch.long),out)
        return outputs


class GatedRecursiveEncoder(RecursiveSetEncoder):
    """Same lossless JSON graph, light batched aggregation at each depth.

    No field selection or pruning: leaf values, field names, types, ordered
    positions and all repeated child edges survive packing. Optional typed
    attributes use five explicit slots and exact known-symbol embeddings,
    with UTF-8 fallback for every unknown symbol.
    Only the within-object Transformer is replaced. Spatial and later set
    interactions continue to use their own Transformers.
    """
    def __init__(self,*args,typed_attributes=False,**kwargs):
        super().__init__(*args,**kwargs)
        d=self.width
        self.typed_attributes=typed_attributes
        if typed_attributes:
            from coc_battle.entity_schema import KEYS,BRANCHES,STATES,KINDS,ROLES
            vocabulary=sorted(set(KEYS)|set(BRANCHES)|set(STATES)|set(KINDS)|set(ROLES)|{'number','boolean','category','vector'})
            self.symbol_ids={s:i for i,s in enumerate(vocabulary)}
            self.known_symbols=nn.Embedding(len(vocabulary),d)
            nn.init.normal_(self.known_symbols.weight,std=.02)
            self.attribute_roles=nn.Parameter(torch.empty(5,d))
            nn.init.normal_(self.attribute_roles,mean=1.,std=.1)
        # Remove the inherited recursive Transformer, not later Transformers.
        del self.pool
        self.gate=nn.Linear(d,d)
        self.aggregate=nn.Sequential(nn.Linear(2*d+2,2*d),nn.GELU(),nn.Linear(2*d,d),nn.LayerNorm(d))

    def pack(self,roots):
        packed=super().pack(roots)
        for step in packed['schedule']:
            # Restore node order from length buckets, then process all sizes
            # together with scatter reductions; there is no padded attention.
            entries=sorted((j,int(nodeid),int(kind)) for js,ids,kinds in step['buckets'] for j,nodeid,kind in zip(js,ids,kinds))
            step['node_ids']=np.asarray([x[1] for x in entries],dtype=np.int64)
            step['node_kinds']=np.asarray([x[2] for x in entries],dtype=np.int64)
            step['owners']=np.repeat(np.arange(len(step['sizes'])),step['sizes'])
        return packed

    def _aggregate_values(self,values,step,depth,tensor,fixed):
        # Packing concatenates each container's children in contiguous runs,
        # including every repeated edge; sizes records their exact lengths.
        # Segment sums avoid CUDA's order-dependent atomic index_add while
        # preserving the same sum and gradients, including empty containers.
        # CPU packing guarantees nonnegative lengths summing to len(values),
        # so unsafe=True avoids an unnecessary GPU validation/synchronization.
        lengths=tensor((depth,'segment-lengths'),lambda:np.asarray(step['sizes'],dtype=np.int64),torch.long)
        counts=tensor((depth,'counts'),lambda:np.asarray(step['sizes'])[:,None],values.dtype)
        total=torch.segment_reduce(values,'sum',lengths=lengths,unsafe=True)
        gated=torch.segment_reduce(values*torch.sigmoid(self.gate(values)),'sum',lengths=lengths,unsafe=True)
        scale=fixed((depth,'count-scale'),lambda:counts.clamp_min(1).sqrt())
        log_counts=fixed((depth,'log-counts'),lambda:counts.log1p())
        nonempty=fixed((depth,'nonempty'),lambda:(counts>0).to(values.dtype))
        pooled=self.aggregate(torch.cat((total/scale,gated/scale,log_counts,nonempty),-1))
        out=pooled+self.types(tensor((depth,'kinds'),step['node_kinds'],torch.long))
        return out

    def container_step(self,outputs,values,step,depth,tensor):
        # Preserve the functional adapter for explicit generic-forward callers.
        def eager_tensor(name,value,dtype=None):
            return tensor(name,value() if callable(value) else value,dtype)
        out=self._aggregate_values(values,step,depth,eager_tensor,lambda name,build:build())
        return outputs.index_copy(0,tensor((depth,'nodes'),step['node_ids'],torch.long),out)

    def forward(self,roots,*,cache_key=None):
        # In the parallel actor, cached inference roots and full replay graphs
        # have different GEMM batch shapes. Keep recursive features in FP32 so
        # their BF16 rounding differences are not amplified by later fusion.
        context=torch.autocast(self.device.type,enabled=False) if getattr(self,'fp32_forward',False) else nullcontext()
        with context:return self._forward(roots,cache_key=cache_key)

    def _forward(self,roots,*,cache_key=None):
        if not roots:return self.types.weight.new_empty((0,self.width))
        packed,tensor,fixed=self._prepare_forward(roots,cache_key)
        leaves,symbols=self._encode_leaves(packed,tensor,fixed)
        # This table is private to one forward. Every read uses index_select,
        # which creates an independent tensor; no consumer retains a view of
        # the table. Its backward needs indices and shape, not source values.
        # Updating only newly produced rows therefore avoids a whole-table
        # forward copy without overwriting an activation saved for backward.
        outputs=self.types.weight.new_zeros((packed['node_count'],self.width))
        if len(packed['leaf_ids']):
            outputs.index_copy_(0,tensor('leaves',packed['leaf_ids'],torch.long),leaves)
        for depth,step in enumerate(packed['schedule']):
            values=outputs.index_select(0,tensor((depth,'children'),step['children'],torch.long))
            values=self._encode_edges(values,symbols,step,depth,tensor,fixed)
            out=self._aggregate_values(values,step,depth,tensor,fixed)
            outputs.index_copy_(0,tensor((depth,'nodes'),step['node_ids'],torch.long),out)
        return self.output(outputs.index_select(0,tensor('roots',packed['indices'],torch.long)))


def typed_json(roots,*,cache=None,owner=None):
    """Lossless semantic adapter for raw, numeric and IPC-flat typed nodes.

    Entity association IDs are absent. Existing catalog filtering remains the
    observable-data boundary, not a new feature-selection mechanism.
    """
    from coc_battle.entity_schema import KINDS,ROLES,type_vocabulary
    from .typed_entity_tensorizer import NumericNode,FlatNode,AttributeSlice,BASE_KEYS
    include_base=getattr(owner,'include_typed_base',False)
    retain_not_applicable=getattr(owner,'retain_not_applicable',False)
    memo={};active=set();fields_by_content={};identities={v:k for k,v in type_vocabulary().items()}
    def convert(n):
        key=('flat',id(n.graph),n.index) if isinstance(n,FlatNode) else ('node',id(n))
        digest=getattr(n,'digest',b'')
        if digest and cache is not None and digest in cache:return cache[digest][0]
        if key in active:raise ValueError('Cyclic typed node')
        if key in memo:return memo[key]
        active.add(key)
        if isinstance(n,(NumericNode,FlatNode)):
            ident=n.type_index;kind=KINDS[n.kind];role=ROLES[n.role]
            attrs=pickle.loads(zlib.decompress(n.blob) if n.digest else n.blob);children=n.children
        else:
            ident=n['type_index'];kind=n['kind'];role=n['role'];attrs=n['attributes'];children=n['configuration']
        if ident and ident not in identities:raise ValueError('Unknown catalog type index')
        fields=[]
        for a in attrs:
            if a['status']=='not_applicable' and not retain_not_applicable:continue
            # Numeric transport retains raw_value: do not double-apply the
            # old policy's signed-log transform, or turn categories into ordinals.
            value=a.get('raw_value',a['value']) if a['status']=='known' else None
            if isinstance(value,np.ndarray):value=value.tolist()
            # Equal attributes are common across hundreds of entities. Share
            # their complete JSON objects before packing so the identity memo
            # skips repeated recursive walks, preserving every occurrence edge.
            field_key=(a['key'],a['branch'],a['status'],a['value_type'],type(value),
                       pickle.dumps(value,protocol=5) if isinstance(value,(dict,list)) else value)
            field=fields_by_content.get(field_key)
            if field is None:
                field={'name':a['key'],'branch':a['branch'],'status':a['status'],'value_type':a['value_type'],'value':value}
                fields_by_content[field_key]=field
            fields.append(field)
        result={'type':'catalog:'+str(identities.get(ident,0)),'kind':kind,'role':role,'attributes':JsonSet(tuple(fields)),
                'configuration':JsonSet(tuple(convert(c) for c in children))}
        if include_base:
            if isinstance(n,(NumericNode,FlatNode)):
                arrays=n.arrays.unpack() if isinstance(n.arrays,AttributeSlice) else n.arrays
                base=arrays[2];meta=(ident,n.kind,n.role)
            else:
                lookup={a['key']:a for a in attrs};base=[]
                for name in BASE_KEYS:
                    a=lookup.get(name);v=a.get('value') if a else None
                    known=bool(a and a['status']=='known' and a['value_type'] in ('number','boolean') and isinstance(v,(int,float,bool,np.number)) and math.isfinite(float(v)))
                    base.extend((float(v) if known else 0.,float(known)))
                meta=(ident,KINDS.index(kind) if kind in KINDS else KINDS.index('configuration'),ROLES.index(role) if role in ROLES else ROLES.index('root'))
            result=TypedObject(result,tuple(meta)+tuple(np.asarray(base,dtype=np.float32).tolist()))
        memo[key]=result;active.remove(key)
        if digest and cache is not None and owner is not None:
            owner._retain(cache,digest,result,len(pickle.dumps(result,protocol=5)),'json_bytes')
        return result
    try:
        return [convert(n) for n in roots]
    finally:
        convert=None
