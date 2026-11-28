"""Measure actual multiprocessing pickle protocol, including numeric packing cost."""
import hashlib,json,pickle,time
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from training.layout_tasks import task_from_record
from training.spatial_draft import DraftBuilder
from training.observation_transport import inference_observation

def main():
    root=Path('runs/layout-exploration-20261116');catalog=json.loads((root/'catalog.json').read_text());rows=[]
    for th in (1,5,10,14,18):
        record=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th)
        scenario,profile=task_from_record(record,7000+th);observation=DraftBuilder(scenario,profile).observation()
        timings={};sizes={}
        for mode in ('original','packed'):
            def operation():
                value=inference_observation(observation) if mode=='packed' else observation
                payload=ForkingPickler.dumps(value);pickle.loads(payload)
                return len(payload)
            operation();trials=[]
            for _ in range(5):
                begin=time.perf_counter()
                for _ in range(100):size=operation()
                trials.append((time.perf_counter()-begin)/100)
            timings[mode]=sorted(trials)[2];sizes[mode]=size
        rows.append(dict(townhall=th,entities=len(observation['entities']),seconds=timings,bytes=sizes,speedup=timings['original']/timings['packed']))
    result=dict(timestamp=time.time(),scope='Draft-state IPC microbenchmark; includes packing, multiprocessing-default pickle and unpickle. Not an end-to-end training speedup.',source_sha256=hashlib.sha256(Path('training/observation_transport.py').read_bytes()).hexdigest(),rows=rows)
    (root/'packed-observation-transport-benchmark.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
