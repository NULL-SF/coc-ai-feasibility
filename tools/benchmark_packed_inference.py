"""ABBA comparison on one unchanged pool/model/case set, with private per-case RNG."""
import hashlib,json,time,statistics
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.verify_idle_batching import clean
from training.layout_tasks import task_from_record
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import sample_plan
from training.process_rollout import ProcessRollouts

def main():
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;root=Path('runs/layout-exploration-20261116')
    catalog=json.loads((root/'catalog.json').read_text());checkpoint=root/'arch-public-stats/latest.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);c=state['config']
    model=SharedSpatialPolicy(recurrent=c['recurrent'],architecture=c.get('architecture','baseline'),public_combat_stats=c.get('public_combat_stats',False),resource_map_attention=c.get('resource_map_attention',False)).cuda();model.load_state_dict(state['model'])
    planned=[]
    for i,th in enumerate((5,8,10,12,14,16,17,18)):
        row=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th)
        torch.manual_seed(74000+i);s,p=task_from_record(row,74000+i);plan,_=sample_plan(model.draft,s,p,minimum_army_fraction=.95,minimum_spell_fraction=.9,require_heroes=True)
        planned.append((row,s,p,plan,torch.cuda.get_rng_state()))
    timings={False:[],True:[]};reference=None;stats=[]
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        with ProcessRollouts(model.combat,env,workers=4,wait_seconds=.005) as pool:
            def collect(packed):
                pending=[pool.submit(s,p,plan,version=state['version'],layout_id=row['entry']['id'],inference_rng_state=rng,packed_inference_observations=packed) for row,s,p,plan,rng in planned]
                return [f.result() for f in pending]
            collect(False) # Cold native initialization excluded from measurements.
            for mode in (False,True,True,False):
                begin=time.perf_counter();actual=collect(mode);seconds=time.perf_counter()-begin
                signatures=[dict(journal=clean(e['journal']),outcome=clean(e['outcome']),score=e['score']) for e,_ in actual]
                if reference is None:reference=signatures
                else:assert signatures==reference,'Numeric transport changed a native trajectory'
                assert all(e['rejected_commands']==0 for e,_ in actual)
                timings[mode].append(seconds);stats.append(dict(packed=mode,seconds=seconds,cases=len(actual)))
                print(json.dumps(stats[-1]),flush=True)
    result=dict(timestamp=time.time(),passed=True,checkpoint=str(checkpoint),version=state['version'],checkpoint_state_config=c,
        checkpoint_tensor_sha256=hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in state['model'].values())).hexdigest(),
        workers=4,cases_per_repeat=8,physical_battles=40,identical_native_trajectories=True,repeats=stats,
        speedup=statistics.mean(timings[False])/statistics.mean(timings[True]),
        scope='Same pool, frozen public-stats policy, eight fixed train cases and private RNG states; ABBA ordering; native startup excluded')
    (root/'packed-inference-throughput-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
