"""Native joint trajectories: compare full PPO updates with static draft graph reuse."""
import copy,hashlib,json,random,statistics,time
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record
from training.spatial_draft import sample_plan
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from training.shared_learner import SharedPPOLearner
from training.models import parameter_vector

def main():
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    root=Path('runs/layout-exploration-20261116');catalog=json.loads((root/'catalog.json').read_text());reports=[]
    for recurrent in (False,True):
        torch.manual_seed(17);model=SharedSpatialPolicy(recurrent=recurrent).cuda()
        checkpoint=root/('gru-mc' if recurrent else 'ff-mc')/'latest.pt';state=torch.load(checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
        planned=[]
        for i,th in enumerate((6,10,14,18)):
            record=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th)
            scenario,profile=task_from_record(record,82000+i);plan,ds=sample_plan(model.draft,scenario,profile,minimum_army_fraction=.95,minimum_spell_fraction=.9,require_heroes=True)
            planned.append((record,scenario,profile,plan,ds))
        entries=[]
        with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
            with ProcessRollouts(model.combat,env,workers=4,wait_seconds=.005,packed_observations=True) as pool:
                futures=[pool.submit(s,p,plan,version=0,layout_id=record['entry']['id']) for record,s,p,plan,ds in planned]
                for (_,s,p,plan,ds),future in zip(planned,futures):
                    result,cs=future.result();assert result['rejected_commands']==0
                    ds[-1]['reward']=result['score'];entries.append(dict(version=0,draft=ds,combat=cs))
        timings={False:[],True:[]};vectors={False:[],True:[]};trials=[]
        original=parameter_vector(model).cpu()
        for reuse in (False,True,True,False):
            candidate=copy.deepcopy(model);candidate.backbone.deduplicate_draft=reuse
            learner=SharedPPOLearner(candidate,epochs=1,minibatch_episodes=4,target_kl=None)
            random.seed(31);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();before=torch.cuda.memory_allocated();start=time.perf_counter()
            update=learner.update(entries);torch.cuda.synchronize();seconds=time.perf_counter()-start
            assert all(update['parameter_deltas'][g]>0 for g in ('backbone','draft','combat'))
            timings[reuse].append(seconds);vectors[reuse].append(parameter_vector(candidate).cpu())
            trials.append(dict(reuse=reuse,seconds=seconds,peak_additional_memory_bytes=torch.cuda.max_memory_allocated()-before,update=update))
            del candidate,learner
        reference=vectors[False][-1];difference=vectors[True][-1]-reference
        relative=float(difference.norm()/(reference-original).norm());maximum=float(difference.abs().max())
        assert maximum<1e-4 and relative<.01,(maximum,relative)
        report=dict(recurrent=recurrent,checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            physical_train_battles=4,draft_steps=sum(len(e['draft']) for e in entries),combat_steps=sum(len(e['combat']) for e in entries),
            speedup=timings[False][-1]/timings[True][-1],cold_inclusive_speedup=statistics.mean(timings[False])/statistics.mean(timings[True]),
            warm_speedup=timings[False][-1]/timings[True][-1],accepted_for_production=not recurrent and timings[False][-1]/timings[True][-1]>1.1,maximum_updated_parameter_difference=maximum,relative_update_difference=relative,
            all_shared_and_phase_parameters_updated=True,trials=trials,passed=True)
        reports.append(report);print(json.dumps(report),flush=True)
    result=dict(timestamp=time.time(),passed=True,reports=reports,scope='Four native train cases per FF/GRU policy; identical joint trajectories and shuffle; final warm ABBA trials exclude first-use initialization; no detached or cross-update cached features')
    (root/'draft-training-reuse-audit.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
