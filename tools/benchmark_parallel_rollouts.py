"""Measure real native rollout throughput at several worker counts on one GPU."""
import argparse,json,random,time
from contextlib import ExitStack
from tools.host_bionic_service import HostBionicService
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from training.layout_tasks import task_from_record
from training.layout_exploration import random_full_plan
from training.spatial_models import SharedSpatialPolicy
from training.parallel_rollout import ParallelRollouts
from training.process_rollout import ProcessRollouts

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,nargs='+',default=[1,2,4]);parser.add_argument('--cases',type=int,default=8);parser.add_argument('--processes',action='store_true');parser.add_argument('--backend',choices=['android','host-bionic'],default='android');a=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(19);torch.backends.cudnn.allow_tf32=False
    root=Path('runs/layout-exploration-20261116');catalog=json.loads((root/'catalog.json').read_text())
    model=SharedSpatialPolicy(recurrent=False).cuda()
    checkpoint=torch.load(root/'ff-mc/latest.pt',map_location='cpu',weights_only=False);model.load_state_dict(checkpoint['model'])
    tasks=[]
    for i in range(max(a.cases,max(a.workers))):
        th=(6,10,14,18)[i%4];item=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th)
        s,p=task_from_record(item,83000+i);plan=random_full_plan(s,p,random.Random(83000+i));tasks.append((s,p,plan,item['entry']['id']))
    results=[]
    with ExitStack() as stack:
        service=stack.enter_context(HostBionicService()) if a.backend=='host-bionic' else None
        for workers in a.workers:
            with HeadlessBattle(backend=a.backend,host_service=service,policy_observer=True,reuse_runtime=True,max_resident_episodes=96) as env:
                with (ProcessRollouts if a.processes else ParallelRollouts)(model.combat,env,workers=workers,wait_seconds=.003) as pool:
                    warm_began=time.perf_counter()
                    warm=[pool.submit(s,p,plan,version=checkpoint['version'],layout_id=ident,label='throughput-warmup') for s,p,plan,ident in tasks[:workers]]
                    for f in warm:f.result()
                    startup=time.perf_counter()-warm_began;start=time.perf_counter()
                    pending=[pool.submit(s,p,plan,version=checkpoint['version'],layout_id=ident,label='throughput-benchmark') for s,p,plan,ident in tasks[:a.cases]]
                    episodes=[f.result()[0] for f in pending];seconds=time.perf_counter()-start
                    result=dict(timestamp=time.time(),backend=a.backend,sampler='process' if a.processes else 'thread',model_version=checkpoint['version'],seed=19,workers=workers,cases=len(episodes),startup_seconds=startup,seconds=seconds,
                        battles_per_minute=60*len(episodes)/seconds,decisions_per_second=sum(e['decisions'] for e in episodes)/seconds,
                        rejected_commands=sum(e['rejected_commands'] for e in episodes),**pool.actor.stats())
                    assert result['rejected_commands']==0,result
                    results.append(result);print(json.dumps(result),flush=True)
                    (root/('host-bionic-process-benchmark.json' if a.processes else 'host-bionic-parallel-benchmark.json' if a.backend=='host-bionic' else 'parallel-rollout-benchmark.json')).write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
