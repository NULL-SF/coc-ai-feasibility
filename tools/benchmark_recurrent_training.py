"""Compare scalar and batched GRU replay using identical saved native trajectories."""
import argparse,copy,hashlib,json,random,time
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
    parser=argparse.ArgumentParser();parser.add_argument('--replay',type=Path);args=parser.parse_args()
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.manual_seed(17)
    root=Path('runs/layout-exploration-20261116');model=SharedSpatialPolicy(recurrent=True).cuda()
    fixture_path=args.replay or root/'recurrent-replay-native-fixture.pt'
    if args.replay:
        fixture=torch.load(fixture_path,map_location='cpu',weights_only=False);state=fixture['state'];entries=fixture['entries'];model.load_state_dict(state['model'])
    else:
        catalog=json.loads((root/'catalog.json').read_text());path=root/'gru-mc/latest.pt';state=torch.load(path,map_location='cpu',weights_only=False);model.load_state_dict(state['model']);planned=[]
        for i,th in enumerate((6,10,14,18)):
            record=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th)
            s,p=task_from_record(record,93000+i);plan,ds=sample_plan(model.draft,s,p,minimum_army_fraction=.95,minimum_spell_fraction=.9,require_heroes=True);planned.append((record,s,p,plan,ds))
        entries=[];outcomes=[]
        with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
            with ProcessRollouts(model.combat,env,workers=4,wait_seconds=.005,packed_observations=True) as pool:
                pending=[pool.submit(s,p,plan,version=0,layout_id=record['entry']['id']) for record,s,p,plan,ds in planned]
                for (_,s,p,plan,ds),future in zip(planned,pending):
                    e,combat=future.result();assert e['rejected_commands']==0;ds[-1]['reward']=e['score'];entries.append(dict(version=0,draft=ds,combat=combat));outcomes.append(e)
        fixture=dict(state=state,entries=entries,outcomes=outcomes,source_checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest());torch.save(fixture,fixture_path,pickle_protocol=5)
    trials=[];vectors={False:[],True:[]};initial=parameter_vector(model).cpu()
    for vectorized in (False,True,True,False):
        candidate=copy.deepcopy(model);learner=SharedPPOLearner(candidate,epochs=1,minibatch_episodes=4,target_kl=None,advantage_method='mc');learner.optimizer.load_state_dict(copy.deepcopy(state['optimizer']));learner.vectorized_recurrent=vectorized
        random.seed(31);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();before=torch.cuda.memory_allocated();start=time.perf_counter();update=learner.update(entries);torch.cuda.synchronize();seconds=time.perf_counter()-start
        assert all(update['parameter_deltas'][k]>0 for k in ('backbone','draft','combat'))
        vectors[vectorized].append(parameter_vector(candidate).cpu());trials.append(dict(vectorized=vectorized,seconds=seconds,peak_additional_memory_bytes=torch.cuda.max_memory_allocated()-before,update=update));del candidate,learner
        print(json.dumps(dict(vectorized=vectorized,seconds=seconds)),flush=True)
    difference=vectors[True][-1]-vectors[False][-1];relative=float(difference.norm()/(vectors[False][-1]-initial).norm());maximum=float(difference.abs().max())
    assert relative<.01 and maximum<1e-4,(relative,maximum)
    speedup=trials[-1]['seconds']/trials[-2]['seconds']
    result=dict(timestamp=time.time(),passed=True,accepted_for_production=speedup>1.1,warm_speedup=speedup,fixture=str(fixture_path),fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),source_version=state['version'],
        maximum_updated_parameter_difference=maximum,relative_update_difference=relative,physical_battles=4,draft_steps=sum(len(e['draft']) for e in entries),combat_steps=sum(len(e['combat']) for e in entries),
        trials=trials,scope='Same four native train cases, source Adam moments, MC objective and shuffle; independent ragged GRU states and 16-step TBPTT; warm final ABBA timings')
    (root/'recurrent-replay-training-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
