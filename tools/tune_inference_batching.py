"""Compare batching waits on fixed native tasks under live stochastic-policy load."""
import argparse,json,random,time,hashlib
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.process_rollout import ProcessRollouts
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from training.layout_exploration import random_full_plan

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);p.add_argument('--cases',type=int,default=24)
    p.add_argument('--waits',type=float,nargs='+',default=[0.,.003,.01,.02]);p.add_argument('--device',default='cuda:0');a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(19);torch.backends.cudnn.allow_tf32=False
    root=Path('runs/layout-exploration-20261116');catalog=json.loads((root/'catalog.json').read_text())
    checkpoint_path=root/'ff-mc/latest.pt'
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    model=SharedSpatialPolicy(recurrent=False).to(a.device);model.load_state_dict(checkpoint['model'])
    tasks=[]
    for i in range(max(a.cases,a.workers)):
        th=(6,10,14,18)[i%4];item=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th)
        s,profile=task_from_record(item,83000+i);plan=random_full_plan(s,profile,random.Random(83000+i))
        tasks.append((s,profile,plan,item['entry']['id']))
    reports=[]
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        with ProcessRollouts(model.combat,env,workers=a.workers,wait_seconds=.003) as pool:
            def submit(cases):
                futures=[pool.submit(s,p,plan,version=checkpoint['version'],layout_id=ident,label='batching-tuning') for s,p,plan,ident in cases]
                return [f.result()[0] for f in futures]
            submit(tasks[:a.workers])
            for wait in a.waits:
                pool.actor.wait_seconds=wait;before=pool.actor.stats();start=time.perf_counter()
                episodes=submit(tasks[:a.cases]);seconds=time.perf_counter()-start;after=pool.actor.stats()
                outcomes=[{k:e[k] for k in ('layout_id','stars','damage','remaining','decisions','rejected_commands')} for e in episodes]
                assert all(e['rejected_commands']==0 for e in episodes)
                calls=after['inference_requests']-before['inference_requests'];batches=after['inference_batches']-before['inference_batches']
                row=dict(timestamp=time.time(),wait_seconds=wait,workers=a.workers,cases=a.cases,seconds=seconds,
                    battles_per_minute=60*a.cases/seconds,mean_inference_batch=calls/max(1,batches),
                    inference_seconds=after['inference_seconds']-before['inference_seconds'],decisions_per_second=sum(e['decisions'] for e in episodes)/seconds,rejected_commands=0,outcomes=outcomes)
                reports.append(row);print(json.dumps({k:v for k,v in row.items() if k!='outcomes'}),flush=True)
                (root/'inference-batching-stochastic-tuning.json').write_text(json.dumps(dict(model_version=checkpoint['version'],source='ff-mc/latest.pt',checkpoint_sha256=checkpoint_sha256,seed=19,device=a.device,results=reports),indent=2))
if __name__=='__main__':main()
