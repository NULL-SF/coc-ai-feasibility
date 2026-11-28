"""Frozen real-observation actor replay; no training or simulator mutation."""
import argparse,copy,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
from training.entity_set_policy import EntitySetPolicy

def replay_worker(model, observations):
    with torch.cuda.device(model.device):
        return model.combat.act_batch(observations,[None]*len(observations))

def measured_worker(model, observations):
    return replay_worker(model,observations)

def main():
    p=argparse.ArgumentParser();p.add_argument('--actors',type=int,required=True);p.add_argument('--output',required=True)
    a=p.parse_args();torch.set_num_threads(1)
    base=Path('runs/entity-set-48g-window-20261122')
    saved=torch.load(base/'source-checkpoint.pt',map_location='cpu',weights_only=False);cfg=saved['config']
    entries=torch.load(base/'panel-0-trajectories.pt',map_location='cpu',weights_only=False)
    model=EntitySetPolicy(native_positions=cfg['native_positions'],layers=cfg['entity_layers'],query_chunk=cfg['entity_query_chunk']).to('cuda:0')
    model.load_state_dict(saved['model']);models=[model]
    for device in ['cuda:1','cuda:3','cuda:4'][:a.actors-1]:
        replica=copy.deepcopy(model).to(device)
        object.__setattr__(replica.combat,'backbone',replica.backbone)
        object.__setattr__(replica.draft,'backbone',replica.backbone)
        models.append(replica)
    # Round-robin environments gives about 2-3 states per actor, matching live batches of nine.
    records=[]
    for tick in range(max(len(e['combat']) for e in entries)):
        records.extend((e['device_group'],e['combat'][tick]['observation']) for e in entries if tick<len(e['combat']))
    batches=[records[i:i+9] for i in range(0,len(records),9)]
    with ThreadPoolExecutor(max_workers=a.actors) as executor:
        def dispatch(batch, measured=False):
            shards=[[o for group,o in batch if a.actors==1 or group==j] for j in range(a.actors)]
            jobs=[executor.submit(measured_worker if measured else replay_worker,m,obs) for m,obs in zip(models,shards) if obs]
            for job in jobs:job.result()
        for batch in batches[:12]:dispatch(batch)
        start=time.perf_counter();states=0;steps=0
        while time.perf_counter()-start<15:
            batch=batches[steps%len(batches)];dispatch(batch,True);states+=len(batch);steps+=1
        elapsed=time.perf_counter()-start
    Path(a.output).write_text(json.dumps(dict(actors=a.actors,seconds=elapsed,states=states,batches=steps,states_per_second=states/elapsed),indent=2))
if __name__=='__main__':main()
