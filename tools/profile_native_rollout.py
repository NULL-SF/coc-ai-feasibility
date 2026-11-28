"""Profile an actual original-engine rollout after native startup warmup."""
import argparse,cProfile,hashlib,json,pstats,random,resource,time
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record
from training.layout_exploration import random_full_plan
from training.layout_rollout import episode
from training.spatial_models import SharedSpatialPolicy

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--device',default='cuda:4')
    parser.add_argument('--townhall',type=int,default=14)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--warmup-episodes',type=int,default=1)
    args=parser.parse_args()
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.manual_seed(9814)
    root=Path('runs/layout-exploration-20261116');catalog=json.loads((root/'catalog.json').read_text())
    row=next(r for r in catalog['eligible'] if r['split']=='validation' and r['entry']['townhall']==args.townhall)
    s,p=task_from_record(row,9814);plan=random_full_plan(s,p,random.Random(9814))
    checkpoint=(args.checkpoint or root/'current-best-policy.pt').resolve();state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    config=state['config']
    model=SharedSpatialPolicy(recurrent=config['recurrent'],map_channels=config.get('map_channels',64),
        residual_blocks=config.get('residual_blocks',2),architecture=config.get('architecture','baseline'),
        public_combat_stats=config.get('public_combat_stats',False),resource_map_attention=config.get('resource_map_attention',False)).to(args.device)
    model.load_state_dict(state['model']);model.eval()
    output=args.output or root/'current-policy-rollout-profile.json'
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        env.reset(s,attack_options=p,army_plan=plan)
        # Warm the model as well as the native process: first CUDA calls and
        # lazy Python imports must not be mistaken for steady-state sampling.
        cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state(args.device) if str(args.device).startswith('cuda') else None
        for _ in range(args.warmup_episodes):
            episode(env,s,p,plan,model.combat,version=state['version'],layout_id=row['entry']['id'],label='profile-warmup')
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:torch.cuda.set_rng_state(cuda_rng,args.device)
        profiler=cProfile.Profile();before=resource.getrusage(resource.RUSAGE_SELF);begin=time.perf_counter()
        profiler.enable();result,steps=episode(env,s,p,plan,model.combat,version=state['version'],layout_id=row['entry']['id'],label='cpu-profile');profiler.disable()
        elapsed=time.perf_counter()-begin;after=resource.getrusage(resource.RUSAGE_SELF)
    profiler.dump_stats(output.with_suffix('.pstats'));stats=pstats.Stats(profiler);top=[]
    for (filename,line,name),(primitive,calls,own,cumulative,callers) in sorted(stats.stats.items(),key=lambda item:item[1][2],reverse=True)[:40]:
        top.append(dict(file=filename,line=line,function=name,calls=calls,self_seconds=own,cumulative_seconds=cumulative))
    report=dict(timestamp=time.time(),checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),config=config,device=args.device,warmup_episodes=args.warmup_episodes,scope='Single cProfile-instrumented native battle with a fixed random-full army; RPC timings include transport and waiting, model timings include CPU preparation. Diagnostic only, not pure native CPU time, a quality evaluation or parallel throughput benchmark.',layout_id=row['entry']['id'],model_version=state['version'],wall_seconds=elapsed,
        process_cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
        native_outcome=result['outcome'],timings=result['timings'],decisions=result['decisions'],rejected_commands=result['rejected_commands'],top_self_time=top)
    output.write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()
