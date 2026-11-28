"""Optional familiar-feature projection; full V3 input is encoded separately.

This projection cannot reject a valid generic detail merely because legacy
embedding tables cannot represent it. Unsupported core fields remain in the
complete shared detail path. No projection is written into observations.
"""
import hashlib
import pickle
import zlib
from collections import OrderedDict
import numpy as np
from coc_battle.entity_schema import KEYS,KINDS,ROLES,STATES,BRANCHES
from .typed_entity_tensorizer import NumericNode,FlatNode,AttributeSlice,attribute_arrays,BASE_KEYS


def core_projection(roots,encoder):
    cache=getattr(encoder,'_projection_cache',None)
    if cache is None:cache=encoder._projection_cache=OrderedDict()
    safe=getattr(encoder,'_native_core_support',None)
    if safe is None:safe=encoder._native_core_support=OrderedDict()
    def native_supported(n):
        if not isinstance(n,(NumericNode,FlatNode)) or not n.digest:return False
        if n.digest in safe:
            safe.move_to_end(n.digest);return safe[n.digest]
        arrays=n.arrays.unpack() if isinstance(n.arrays,AttributeSlice) else n.arrays
        integers,_,_,_,_,positions=arrays
        ok=0<=n.type_index<encoder.types.num_embeddings
        if len(integers):ok=ok and int(integers[:,4].min())>=0 and int(integers[:,4].max())<encoder.categories.num_embeddings
        if len(positions):ok=ok and int(positions.min())>=0 and int(positions.max())<encoder.vector_positions.num_embeddings
        ok=ok and all(native_supported(c) for c in n.children)
        safe[n.digest]=ok
        while len(safe)>32768:safe.popitem(last=False)
        return ok
    memo={};active=set()
    def convert(n):
        # The native wire representation already contains the exact numeric
        # arrays used by V2. Keep it intact instead of decoding, filtering,
        # compressing and hashing the same supported records a second time.
        if native_supported(n):return n
        digest=getattr(n,'digest',b'')
        key=digest or hashlib.sha256(pickle.dumps(n,protocol=5)).digest()
        if key in cache:cache.move_to_end(key);return cache[key]
        if key in active:raise ValueError('Cyclic core configuration')
        if key in memo:return memo[key]
        active.add(key)
        if isinstance(n,(NumericNode,FlatNode)):
            attrs=pickle.loads(zlib.decompress(n.blob) if n.digest else n.blob)
            ident,kind,role=n.type_index,n.kind,n.role;children=n.children
        else:
            attrs=n['attributes'];ident=n['type_index']
            kind=KINDS.index(n['kind']) if n['kind'] in KINDS else KINDS.index('configuration')
            role=ROLES.index(n['role']) if n['role'] in ROLES else ROLES.index('root')
            children=n['configuration']
        selected=[]
        for a in attrs:
            key_id=a.get('key_id')
            if a.get('key') not in KEYS or not isinstance(key_id,(int,np.integer)) or KEYS[a['key']]!=key_id or not 0<=key_id<1024:continue
            if a.get('status') not in STATES or a.get('branch') not in BRANCHES:continue
            typ=a.get('value_type');v=a.get('value')
            if typ not in ('number','boolean','category','vector'):continue
            if a['status']=='known':
                if typ=='category' and (not isinstance(v,(int,np.integer)) or not 0<=v<encoder.categories.num_embeddings):continue
                if typ=='vector' and (not isinstance(v,(list,tuple,np.ndarray)) or len(v)>64 or any(not isinstance(x,(int,float,bool,np.number)) for x in v)):continue
                if a['key'] in BASE_KEYS and not isinstance(v,(int,float,bool,np.number)):continue
                if typ in ('number','boolean') and not isinstance(v,(int,float,bool,np.number)):continue
            selected.append(a)
        blob=pickle.dumps(selected,protocol=5)
        children=tuple(convert(c) for c in children)
        index=ident if 0<=ident<encoder.types.num_embeddings else 0
        compressed=zlib.compress(blob,1)
        descriptor=(index,kind,role,compressed,tuple(c.digest for c in children))
        projected_digest=hashlib.sha256(pickle.dumps(descriptor,protocol=5)).digest()
        result=NumericNode(index,kind,role,compressed,attribute_arrays(blob),children,projected_digest)
        memo[key]=result;active.remove(key);cache[key]=result
        while len(cache)>8192:cache.popitem(last=False)
        return result
    try:return [convert(n) for n in roots]
    finally:
        convert=None
        native_supported=None
