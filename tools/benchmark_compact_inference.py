"""Matched real native rollouts; optional delta IPC versus full typed packets."""
from pathlib import Path
import json,time,torch,os
from training.process_rollout import ProcessRollouts
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
BASE=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')

# Benchmark-only stripping: retain complete replay observations.
from training.observation_transport import EpisodeObservationTransport
_original_direct=EpisodeObservationTransport.prepare_direct_delta
def _compact_direct(self,observation,encoder):
    payload=_original_direct(self,observation,encoder)
    if os.environ.get('COC_BENCH_COMPACT')=='1':
        from training.observation_transport import compact_typed_inference
        payload=compact_typed_inference(payload)
    return payload
EpisodeObservationTransport.prepare_direct_delta=_compact_direct

def main():
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    cfg=json.loads((BASE/'typed-memory-gru-fresh-20261121-grouped/config.json').read_text())
    records=[r for r in json.loads((BASE/'th11-ordinary-home-21train-6validation-v1.json').read_text())['eligible'] if r['split']=='train'][:2]
    reports={};device='cuda:2'
    for compact in (False,True):
        wait=.010
        os.environ['COC_BENCH_COMPACT']=str(int(compact))
        delta=True;direct=True
        torch.manual_seed(17)
        model=SharedSpatialPolicy(architecture='hybrid',map_channels=32,native_positions=True,input_encoding='typed-entities-v1').to(device)
        with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env,ProcessRollouts(model.combat,env,workers=16,max_batch=64,wait_seconds=wait,packed_observations=True,packed_trajectories=True,delta_transport=delta,direct_delta=direct) as pool:
            phases={}
            for phase,cases in [('warmup',16),('measured',32)]:
                jobs=[];start=time.perf_counter();before=pool.stats()
                for i in range(cases):
                    rec=records[(i//16)%2];s,_=task_from_record(rec,1500000+(i//16)%2)
                    s.update(policy_input_encoding='typed-entities-v1',policy_native_positions=True,policy_position_subdivisions=2,policy_wait_ticks=cfg['wait_ticks'])
                    rng=torch.Generator(device=device).manual_seed(10000+i).get_state()
                    jobs.append(pool.submit(s,cfg['fixed_attack']['profile'],cfg['fixed_attack']['plan'],version=0,layout_id=rec['entry']['id'],label='delta-benchmark',inference_rng_state=rng))
                results=[f.result() for f in jobs];elapsed=time.perf_counter()-start;stats=pool.stats()
                phases[phase]=dict(seconds=elapsed,inference_seconds=stats['inference_seconds']-before['inference_seconds'],requests=stats['inference_requests']-before['inference_requests'],batches=stats['inference_batches']-before['inference_batches'],outcomes=[dict(score=e['score'],decisions=e['decisions'],rejected=e['rejected_commands']) for e,_ in results])
            reports[str(compact)]=phases
            assert not pool.delta_decoders,'Episode receiver dictionaries not released'
        del model;torch.cuda.empty_cache()
        print(json.dumps({'compact':compact,'measured':phases['measured']}),flush=True)
    a=reports['False']['measured'];b=reports['True']['measured'];reports['matched_outcomes']=a['outcomes']==b['outcomes'];reports['speedup']=a['seconds']/b['seconds']
    reports['scope']='32 warmed real episodes per mode;16workers;explicit per-episode RNG;concurrent formal jobs may affect timing;not full optimizer comparison'
    (BASE/'typed-memory-comparison-20261121-grouped/compact-inference-benchmark.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps({'speedup':reports['speedup'],'matched_outcomes':reports['matched_outcomes']}))
if __name__=='__main__':main()
