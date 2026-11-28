"""Real battles: same checkpoint, seeded episodes, 32 CPUs, 1 versus 4 actors."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import statistics
import time
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.entity_set_policy import EntitySetPolicy
from training.group_relative import group_advantages
from training.layout_tasks import task_from_record,training_case
from training.layout_exploration import sample_device_drafts
from training.multigpu_grpo import MultiGPUGroupLearner
from training.process_rollout import ProcessRollouts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False);cfg=saved['config']
    catalog=json.loads(args.catalog.read_text());devices=cfg['training_devices']
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    model=EntitySetPolicy(native_positions=cfg['native_positions'],layers=cfg['entity_layers'],query_chunk=cfg['entity_query_chunk']).to(devices[0])
    learner=MultiGPUGroupLearner(model,devices=devices,include_draft=True,advantage_method='grpo',epochs=4,
        minibatch_episodes=32,entropy=cfg['entropy'],learning_rate=cfg['lr'],backbone_learning_rate=cfg['lr']/3)
    report=dict(checkpoint_version=saved['version'],workers=32,batch_size=32,group_size=8,epochs=4,
        scope='Frozen checkpoint, per-episode seeded draft and combat RNG; 32 CPU workers; one actor versus four group-affine actors including draft; warmup then ABBA across two panels. All final trajectories reuse the exact centralized actor inputs.',trials=[],update_trials=[])
    def sync():
        for device in devices:torch.cuda.synchronize(device)
    def reset():
        model.load_state_dict(saved['model']);learner.optimizer.load_state_dict(deepcopy(saved['optimizer']));learner.version=saved['version']
    def save():args.output.write_text(json.dumps(report,indent=2)+'\n')
    def tasks_for(panel,panel_index):
        tasks=[]
        for i,item in enumerate(panel):
            s,_=task_from_record(item,200000+saved['cursor']+panel_index*4+i)
            s.update(policy_entity_set_current=True,policy_entity_set_draft=True,policy_input_encoding='typed-entities-v1',
                policy_native_positions=cfg['native_positions'],policy_position_subdivisions=cfg['position_subdivisions'],policy_wait_ticks=cfg['wait_ticks'])
            tasks.extend((deepcopy(s),deepcopy(item['profile'])) for _ in range(8))
        return tasks
    def trial(pool,count,panel,panel_index,warmup=False):
        reset();sync()
        pool.inference_models=[r.combat for r in learner.replicas[:count]]
        # Thread pool was constructed with four actors and remains alive for both modes.
        before=pool.stats();start=time.perf_counter();transfer=time.perf_counter()
        if count==4:
            for r in learner.replicas[1:]:r.load_state_dict(model.state_dict())
        sync();transfer=time.perf_counter()-transfer
        tasks=tasks_for(panel,panel_index);assignment=[i//8 if count==4 else 0 for i in range(32)]
        seeds=[870000+panel_index*32+i for i in range(32)]
        draft_start=time.perf_counter()
        drafted,rng=sample_device_drafts(learner.replicas[:count],tasks,assignment,seeds=seeds)
        draft_seconds=time.perf_counter()-draft_start;rollout_start=time.perf_counter()
        futures=[pool.submit(s,p,plan,version=learner.version,layout_id=panel[i//8]['entry']['id'],
            label='optimized-pipeline-benchmark',reward_mode=cfg['reward_mode'],inference_rng_state=rng[i],device_index=assignment[i])
            for i,((s,p),(plan,_)) in enumerate(zip(tasks,drafted))]
        samples=[f.result(timeout=900) for f in futures];rollout_seconds=time.perf_counter()-rollout_start
        elapsed=time.perf_counter()-start;after=pool.stats()
        assert all(e['outcome']['ended'] and e['rejected_commands']==0 for e,_ in samples)
        assert all(step['observation']['typed_entities']['numeric_nodes']==3 for _,steps in samples for step in steps)
        row=dict(warmup=warmup,actors=count,panel=panel_index,weight_sync_seconds=transfer,draft_seconds=draft_seconds,
            rollout_seconds=rollout_seconds,collection_seconds=elapsed,battles_per_minute=1920/elapsed,
            draft_decisions=sum(len(ds) for _,ds in drafted),combat_decisions=sum(len(cs) for _,cs in samples),
            inference_seconds=after['inference_seconds']-before['inference_seconds'],
            inference_device_requests={k:v-before['inference_device_requests'].get(k,0) for k,v in after['inference_device_requests'].items()},
            scores=[e['score'] for e,_ in samples],plans=[plan for plan,_ in drafted],rejected_commands=0)
        print(json.dumps({k:v for k,v in row.items() if k not in ('scores','plans')}),flush=True)
        report['trials'].append(row);save()
        if warmup:
            entries=[]
            for first in range(0,32,8):
                adv,_=group_advantages([e['score'] for e,_ in samples[first:first+8]])
                for i,value in enumerate(adv,first):
                    draft=drafted[i][1]
                    if draft:draft[-1]['reward']=samples[i][0]['score']
                    entries.append(dict(version=saved['version'],draft=draft,combat=samples[i][1],device_group=i//8,group_advantage=value))
            # Same records, encoder-cache baseline versus complete input/sync optimizations.
            reference=None
            for index,optimized in enumerate((False,True,True,False)):
                reset();learner.optimize_updates=optimized
                for replica in learner.replicas:replica.backbone.optimize_inputs=optimized
                sync();began=time.perf_counter();stats=learner.update(entries);sync();dt=time.perf_counter()-began
                weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if v.is_floating_point()}
                if reference is None:reference=weights
                diff=max(float((v-reference[k]).abs().max()) for k,v in weights.items())
                assert diff<3e-5,(optimized,diff)
                assert stats['initial_replay_max_abs_log_ratio']<1e-4
                update=dict(optimized=optimized,seconds=dt,parameter_max_abs_difference=diff,optimizer_steps=stats['optimizer_steps'],
                    replay_error=stats['initial_replay_max_abs_log_ratio'],cache_stats=stats['training_input_cache'])
                report['update_trials'].append(update);print(json.dumps(update),flush=True);save()
            learner.optimize_updates=True
            for replica in learner.replicas:replica.backbone.optimize_inputs=True
    panels=[[training_case(catalog,saved['cursor']+p*4+i,seed=cfg['seed']) for i in range(4)] for p in range(2)]
    # Isolate draft preprocessing as well: original raw input versus shared
    # immutable numeric definitions, using the same per-episode RNG streams.
    from training import observation_transport
    prepare=observation_transport.prepare_entity_set_draft
    report['draft_input_trials']=[]
    reference_plans=None
    try:
        for optimized in (False,True,True,False):
            reset();model.backbone.optimize_inputs=optimized
            observation_transport.prepare_entity_set_draft=prepare if optimized else lambda obs,cache:obs
            tasks=tasks_for(panels[0],0);sync();began=time.perf_counter()
            drafted,_=sample_device_drafts([model],tasks,[0]*32,seeds=[870000+i for i in range(32)])
            sync();dt=time.perf_counter()-began;plans=[p for p,_ in drafted]
            if reference_plans is None:reference_plans=plans
            row=dict(optimized=optimized,seconds=dt,identical_plans=plans==reference_plans,
                     decisions=sum(len(ds) for _,ds in drafted))
            report['draft_input_trials'].append(row);print(json.dumps({'draft_input_trial':row}),flush=True);save()
    finally:
        observation_transport.prepare_entity_set_draft=prepare;model.backbone.optimize_inputs=True
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True,max_resident_episodes=96) as env:
        with ProcessRollouts(model.combat,env,workers=32,max_batch=32,wait_seconds=.003,packed_observations=True,
            packed_trajectories=True,inference_models=[r.combat for r in learner.replicas]) as pool:
            trial(pool,1,panels[0],0,warmup=True)
            for pi,order in enumerate(((1,4),(4,1))):
                for count in order:trial(pool,count,panels[pi],pi)
    report['summary']=[]
    for count in (1,4):
        rows=[r for r in report['trials'] if not r['warmup'] and r['actors']==count]
        report['summary'].append(dict(actors=count,**{k:statistics.mean(r[k] for r in rows) for k in
            ('weight_sync_seconds','draft_seconds','rollout_seconds','collection_seconds','battles_per_minute')}))
    paired=[]
    for pi in range(2):
        rows=[r for r in report['trials'] if not r['warmup'] and r['panel']==pi]
        paired.append(dict(panel=pi,identical_plans=rows[0]['plans']==rows[1]['plans'],identical_scores=rows[0]['scores']==rows[1]['scores']))
    report['paired_outputs']=paired
    one,four=report['summary'];report['selected_actors']=4 if four['collection_seconds']<one['collection_seconds']*.97 else 1
    report['limits']='Two training panels, one trial per actor mode per panel; deterministic seeds reduce trajectory differences but cross-device floating point may alter sampled actions. Selection uses full collection time, requiring at least 3% four-actor gain.'
    save();print(json.dumps({'summary':report['summary'],'selected_actors':report['selected_actors'],'paired_outputs':paired}),flush=True)

if __name__=='__main__':main()
