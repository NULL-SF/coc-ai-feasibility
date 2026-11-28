"""Pair serial fixed-seed evaluation with private-RNG batched native evaluation."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.verify_idle_batching import clean
from training.layout_tasks import task_from_record
from training.layout_rollout import episode
from training.spatial_draft import sample_plan
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts

def digest(obs):
    raw=json.dumps(obs,sort_keys=True,separators=(',',':'),default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()).encode()
    return hashlib.sha256(raw).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--packed',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    root=Path('runs/layout-exploration-20261116');catalog=json.loads((root/'catalog.json').read_text());reports=[]
    for recurrent in (False,True):
        torch.manual_seed(17);model=SharedSpatialPolicy(recurrent=recurrent).cuda();name='gru-mc' if recurrent else 'ff-mc'
        state=torch.load(root/name/'latest.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
        planned=[]
        for i,th in enumerate((6,10,14,18)):
            row=next(r for r in catalog['eligible'] if r['split']=='validation' and r['entry']['townhall']==th)
            seed=71000+i;torch.manual_seed(seed);s,p=task_from_record(row,seed);plan,_=sample_plan(model.draft,s,p)
            planned.append((row,s,p,plan,torch.cuda.get_rng_state()))
        with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
            with ProcessRollouts(model.combat,env,workers=4,wait_seconds=.005,packed_observations=args.packed) as pool:
                def parallel():
                    pending=[pool.submit(s,p,plan,version=state['version'],layout_id=row['entry']['id'],label='validation',inference_rng_state=rng) for row,s,p,plan,rng in planned]
                    return [future.result() for future in pending]
                parallel() # Initialize the four owned native workers before timing.
                row,s,p,plan,rng=planned[0];env.reset(s,attack_options=p,army_plan=plan)
                references=[];begin=time.perf_counter()
                for row,s,p,plan,rng in planned:
                    torch.cuda.set_rng_state(rng)
                    references.append(episode(env,s,p,plan,model.combat,version=state['version'],layout_id=row['entry']['id'],label='validation'))
                serial_seconds=time.perf_counter()-begin
                global_rng=torch.cuda.get_rng_state();begin=time.perf_counter();actual=parallel();parallel_seconds=time.perf_counter()-begin
                assert torch.equal(global_rng,torch.cuda.get_rng_state()),'Evaluation changed global CUDA RNG'
                for (a,sa),(b,sb) in zip(references,actual):
                    assert clean(a['journal'])==clean(b['journal']),a['layout_id']
                    assert clean(a['outcome'])==clean(b['outcome']),a['layout_id']
                    assert [digest(s['observation']) for s in sa]==[digest(s['observation']) for s in sb]
                    assert [s['ticks'] for s in sa]==[s['ticks'] for s in sb]
                    assert a['rejected_commands']==b['rejected_commands']==0
                reports.append(dict(recurrent=recurrent,checkpoint=str(root/name/'latest.pt'),model_version=state['version'],checkpoint_sha256=hashlib.sha256((root/name/'latest.pt').read_bytes()).hexdigest(),cases=4,identical_observations=True,identical_commands=True,identical_native_outcomes=True,global_rng_unchanged=True,serial_seconds=serial_seconds,parallel_seconds=parallel_seconds,speedup=serial_seconds/parallel_seconds))
                print(json.dumps(reports[-1]),flush=True)
    result=dict(passed=True,packed_inference_observations=args.packed,reports=reports)
    (root/('packed-inference-native-audit.json' if args.packed else 'parallel-evaluation-audit.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
