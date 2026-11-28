"""Episode-scoped lossless typed-input dictionary; no learned values cached."""
from .typed_entity_tensorizer import NumericNode,node_descriptor,AttributeSlice


class DeltaEncoder:
    def __init__(self):self.seen={}

    def encode(self,payload):
        new=[]
        def visit(node):
            descriptor=node_descriptor(node);previous=self.seen.get(node.digest)
            if previous is not None:
                if previous!=descriptor:raise ValueError('Delta content digest collision')
                return node.digest
            for child in node.children:visit(child)
            arrays=node.arrays.unpack() if isinstance(node.arrays,AttributeSlice) else node.arrays
            new.append((node.type_index,node.kind,node.role,node.blob,arrays,descriptor[4],node.digest))
            self.seen[node.digest]=descriptor
            return node.digest
        roots={key:tuple(visit(n) for n in payload[key]) for key in ('entities','resources','operations')}
        roots['context']=visit(payload['context'])
        metadata={key:value for key,value in payload.items() if key not in ('entities','resources','operations','context','numeric_nodes')}
        return dict(delta_nodes=1,new=new,roots=roots,metadata=metadata)


class DeltaDecoder:
    def __init__(self):self.nodes={};self.descriptors={}

    def decode(self,packet):
        if packet.get('delta_nodes')!=1:raise ValueError('Invalid delta protocol')
        for type_index,kind,role,blob,arrays,children,digest in packet['new']:
            descriptor=(type_index,kind,role,blob,children)
            if digest in self.nodes:
                if self.descriptors[digest]!=descriptor:raise ValueError('Delta content digest collision')
                continue
            self.nodes[digest]=NumericNode(type_index,kind,role,blob,arrays,tuple(self.nodes[c] for c in children),digest)
            self.descriptors[digest]=descriptor
        result=dict(packet['metadata'],numeric_nodes=3)
        for key in ('entities','resources','operations'):result[key]=[self.nodes[d] for d in packet['roots'][key]]
        result['context']=self.nodes[packet['roots']['context']]
        return result


import pickle,hashlib
from coc_battle.entity_schema import KINDS,ROLES
from .typed_entity_tensorizer import attribute_arrays,wire_key

class RawDeltaEncoder:
    def __init__(self):self.seen={};self.decoder=DeltaDecoder()
    def encode(self,payload):
        new=[];memo={}
        def visit(node):
            if id(node) in memo:return memo[id(node)]
            children=tuple(visit(c) for c in node['configuration'])
            raw=pickle.dumps(node['attributes'],protocol=5)
            descriptor=(node['type_index'],KINDS.index(node['kind']),ROLES.index(node['role']),wire_key(raw),children)
            digest=hashlib.sha256(pickle.dumps(descriptor,protocol=5)).digest()
            previous=self.seen.get(digest)
            if previous is None:
                new.append((*descriptor[:4],attribute_arrays(raw),children,digest));self.seen[digest]=descriptor
            elif previous!=descriptor:raise ValueError('Content collision')
            memo[id(node)]=digest;return digest
        roots={key:tuple(visit(n) for n in payload[key]) for key in ('entities','resources','operations')};roots['context']=visit(payload['context'])
        metadata={key:value for key,value in payload.items() if key not in ('entities','resources','operations','context','numeric_nodes')}
        return dict(delta_nodes=1,new=new,roots=roots,metadata=metadata)
