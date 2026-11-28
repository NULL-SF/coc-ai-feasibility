"""Compare lossless snapshot decoding and name-cache state with archived code."""
import hashlib,json,struct,time,zipfile
from pathlib import Path
from coc_battle._legacy import NATIVE
import packed_battle_observations as current

class Names:
    def __init__(self):self.calls=[]
    def names(self,pointers):
        self.calls.append(pointers)
        return [None if int(p,16)%17==0 else '' if int(p,16)%19==0 else 'name-'+p for p in pointers]

def payload(frames,entities,first_pointer=0x1000):
    result=[]
    for step in range(1,frames+1):
        result.append(current.HEADER.pack(current.MAGIC,step,step*16,100+step,0,0,entities,2))
        result.extend(current.INVENTORY.pack(4000000+i,8+i,1+i) for i in range(2))
        for i in range(entities):
            pointer=first_pointer+i%31;data=4000000+i%13
            result.append(current.ENTITY.pack(pointer,i,i%11,i%2,data,-512+i,step*512,100-i,100,step%2,i%3!=0))
    return b''.join(result)

def main():
    root=Path('runs/layout-exploration-20261116');reference=json.loads((root/'packed-decoder-reference.json').read_text())
    with zipfile.ZipFile(reference['source_snapshot']) as archive:source=archive.read('native-engine-research/packed_battle_observations.py')
    assert hashlib.sha256(source).hexdigest()==reference['source_sha256']['native-engine-research/packed_battle_observations.py']
    namespace={};exec(compile(source,'<archived-packed-decoder>','exec'),namespace);original=namespace['PackedObservations']
    candidate={};exec(compile((root/'performance-candidates/packed-decoder-name-cache.py').read_bytes(),'<candidate-packed-decoder>','exec'),candidate)
    old_rpc,new_rpc=Names(),Names();a,b=original(old_rpc),candidate['PackedObservations'](new_rpc);cases=0
    for frames,entities,pointer in ((1,0,0x1000),(1,3,0x1000),(8,500,0x1000),(3,500,0x1010),(1,500,0x1000)):
        raw=payload(frames,entities,pointer);expected=a.decode(raw,0,frames);actual=b.decode(raw,0,frames)
        assert expected==actual and a.names==b.names and list(a.data_names.items())==list(b.data_names.items())
        assert a.last_packets==b.last_packets and old_rpc.calls==new_rpc.calls
        cases+=1
    raw=payload(8,500);before=after=0.
    for _ in range(20):
        start=time.perf_counter();a.decode(raw,0,8);before+=time.perf_counter()-start
        start=time.perf_counter();b.decode(raw,0,8);after+=time.perf_counter()-start
    for raw in (b'x',payload(1,3)[:-1],b'xxxx'+payload(1,3)[4:]):
        errors=[]
        for decoder in (a,b):
            try:decoder.decode(raw,0,1)
            except ValueError as exc:errors.append(str(exc))
        assert len(errors)==2 and errors[0]==errors[1]
    result=dict(passed=True,accepted=False,fixtures=cases,entities_per_timed_batch=4000,repeats=20,reference_seconds=before,optimized_seconds=after,speedup=before/after,
        identical_frames=True,identical_cache_state=True,identical_raw_packets=True,identical_validation_errors=True,reference_source_sha256=hashlib.sha256(source).hexdigest())
    (root/'packed-decoder-cache-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
