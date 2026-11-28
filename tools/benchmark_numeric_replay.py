"""ABBA PPO replay transport comparison; native fixtures preserve exact decisions."""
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

def model_from(c):
    return SharedSpatialPolicy(recurrent=c['recurrent'],architecture=c.get('architecture','baseline'),map_channels=c.get('map_channels',64),residual_blocks=c.get('residual_blocks',2),public_combat_stats=c.get('public_combat_stats',False),resource_map_attention=c.get('resource_map_attention',False)).cuda()

def main():
    torch.set_num_threads(1);torch.cuda.set_device(4);torch.backends.cudnn.allow_tf32=False
    root=Path('runs/layout-exploration-20261116');reports=[]
    for recurrent in (False,True):
        fixture_path=root/('recurrent-replay-native-fixture.pt' if recurrent else 'feedforward-replay-native-fixture.pt')
        if fixture_path.exists():fixture=torch.load(fixture_path,map_location='cpu',weights_only=False)
        else:
            checkpoint=(root/'current-best-policy.pt').resolve();state=torch.load(checkpoint,map_location='cpu',weights_only=False);model=model_from(state['config']);model.load_state_dict(state['model']);catalog=json.loads((root/'catalog.json').read_text());planned=[]
            for i,th in enumerate((6,10,14,18)):
                row=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th)
                torch.manual_seed(94000+i);s,p=task_from_record(row,94000+i);plan,ds=sample_plan(model.draft,s,p,minimum_army_fraction=.95,minimum_spell_fraction=.9,require_heroes=True);planned.append((row,s,p,plan,ds))
            entries=[];outcomes=[]
            with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
                with ProcessRollouts(model.combat,env,workers=4,wait_seconds=.005,packed_observations=True) as pool:
                    pending=[pool.submit(s,p,plan,version=0,layout_id=row['entry']['id']) for row,s,p,plan,ds in planned]
                    for (_,s,p,plan,ds),future in zip(planned,pending):
                        e,cs=future.result();assert e['rejected_commands']==0;ds[-1]['reward']=e['score'];entries.append(dict(version=0,draft=ds,combat=cs));outcomes.append(e)
            fixture=dict(state=state,entries=entries,outcomes=outcomes,source_checkpoint=str(checkpoint),source_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest());torch.save(fixture,fixture_path,pickle_protocol=5);del model
        state=fixture['state'];entries=fixture['entries'];model=model_from(state['config']);model.load_state_dict(state['model']);initial=parameter_vector(model).cpu();trials=[];vectors={False:[],True:[]}
        for index,packed in enumerate((False,False,True,True,False)):
            candidate=copy.deepcopy(model);candidate.backbone.deduplicate_draft=not recurrent
            learner=SharedPPOLearner(candidate,epochs=3,minibatch_episodes=4,target_kl=None,advantage_method='mc');learner.optimizer.load_state_dict(copy.deepcopy(state['optimizer']));learner.vectorized_recurrent=recurrent;learner.numeric_replay=packed
            random.seed(31);torch.cuda.synchronize();start=time.perf_counter();update=learner.update(entries);torch.cuda.synchronize();seconds=time.perf_counter()-start
            assert all(update['parameter_deltas'][g]>0 for g in ('backbone','draft','combat'))
            if index:
                trials.append(dict(packed=packed,seconds=seconds,update=update));vectors[packed].append(parameter_vector(candidate).cpu())
                print(json.dumps(dict(recurrent=recurrent,packed=packed,seconds=seconds)),flush=True)
            del candidate,learner
        difference=vectors[True][-1]-vectors[False][-1];relative=float(difference.norm()/(vectors[False][-1]-initial).norm());maximum=float(difference.abs().max());assert relative<.01 and maximum<1e-4,(relative,maximum)
        speedup=statistics.mean(t['seconds'] for t in trials if not t['packed'])/statistics.mean(t['seconds'] for t in trials if t['packed'])
        reports.append(dict(recurrent=recurrent,passed=True,accepted=speedup>1.05,speedup=speedup,maximum_updated_parameter_difference=maximum,relative_update_difference=relative,fixture=str(fixture_path),fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),trials=trials))
    result=dict(timestamp=time.time(),passed=True,reports=reports,scope='Native FF entity-relations and GRU trajectories; identical source Adam state, three MC PPO epochs and shuffle. Warm ABBA whole-update timings include packing; static draft identity retained; raw source observations untouched.')
    (root/'numeric-replay-training-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
