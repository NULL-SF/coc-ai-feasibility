"""Isolated raw-to-delta prototype; not used by the live training workers."""
import pickle,hashlib,time,json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from training.typed_entity_tensorizer import numeric_payload,flat_payload,attribute_arrays,wire_key,pack_nodes
from training.typed_delta_transport import DeltaEncoder,DeltaDecoder
from coc_battle.entity_schema import KINDS,ROLES
from training.layout_tasks import task_from_record
from coc_battle.army_plan import compile_army_plan
from coc_battle.spatial import SpatialObserver
BASE=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')

class RawDeltaEncoder:
    def __init__(self):self.seen={}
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

def main():
    cfg=json.loads((BASE/'typed-memory-gru-fresh-20261121-delta/config.json').read_text());rec=next(r for r in json.loads((BASE/'th11-ordinary-home-21train-6validation-v1.json').read_text())['eligible'] if r['split']=='train')
    s,_=task_from_record(rec,1500000);s=compile_army_plan(s,cfg['fixed_attack']['profile'],cfg['fixed_attack']['plan']);s.update(policy_input_encoding='typed-entities-v1',policy_native_positions=True,policy_position_subdivisions=2)
    observer=SpatialObserver(s,cfg['fixed_attack']['profile']);payloads=[observer.build(dict(step=i*8,destruction=i,ended=False,inventory=[]),dict(observation_step=i*8,entities=[],deployment_mask=[1]*2500,deployment_mask_half=[1]*10000))['typed_entities'] for i in range(64)]
    report={};results={}
    for mode in ['current','direct']:
        encoder=DeltaEncoder() if mode=='current' else RawDeltaEncoder();packets=[];start=time.perf_counter()
        for payload in payloads:packets.append(encoder.encode(flat_payload(numeric_payload(payload))) if mode=='current' else encoder.encode(payload))
        report[mode]=dict(seconds=time.perf_counter()-start,bytes=sum(len(pickle.dumps(p,protocol=5)) for p in packets));decoder=DeltaDecoder();results[mode]=[decoder.decode(pickle.loads(pickle.dumps(p,protocol=5))) for p in packets]
    for a,b in zip(results['current'],results['direct']):
        assert a['entities'][0].digest==b['entities'][0].digest
        first=pack_nodes(a['entities']+a['operations']+[a['context']]);second=pack_nodes(b['entities']+b['operations']+[b['context']])
        for key in first:
            if key=='schedule':
                for aa,bb in zip(first[key],second[key]):
                    for x,y in zip(aa,bb):np.testing.assert_array_equal(x,y)
            else:np.testing.assert_array_equal(first[key],second[key])
    report.update(frames=64,tensorizer_arrays_equal=True,scope='Worker typed encoding only; static initial snapshots, not full battle throughput')
    print(json.dumps(report,indent=2));(BASE/'typed-memory-comparison-20261121-delta/direct-delta-encoding-benchmark.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
