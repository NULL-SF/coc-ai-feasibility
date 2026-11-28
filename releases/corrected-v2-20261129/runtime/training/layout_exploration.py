"""Shared-backbone ablations on mixed original layouts, stopping on plateau."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import zipfile
import uuid
import os
import torch
from coc_battle.compute import resolve_model_device
from coc_battle import HeadlessBattle
from .layout_tasks import task_from_record,training_case,townhall_balanced_training_case,select_cases,select_proportional_cases,ATTACK_POLICY
from .layout_rollout import episode
from .spatial_models import SharedSpatialPolicy
from .spatial_draft import DraftBuilder,sample_plan,sample_plans
from .shared_learner import SharedPPOLearner
from .parallel_rollout import ParallelRollouts
from .process_rollout import ProcessRollouts
from tools.host_bionic_service import HostBionicService


def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def sample_device_drafts(replicas,tasks,assignment,*,seeds=None,**kwargs):
    """Sample independent drafts on assigned replicas and restore input order."""
    if len(tasks)!=len(assignment) or any(i<0 or i>=len(replicas) for i in assignment):raise ValueError('Invalid draft device assignment')
    if seeds is not None and len(seeds)!=len(tasks):raise ValueError('Invalid draft seeds')
    results=[None]*len(tasks);rng_states=[None]*len(tasks)
    def run(i,indices):
        replica=replicas[i]
        with torch.cuda.device(replica.device):
            generators=([torch.Generator(device=replica.device).manual_seed(seeds[j]) for j in indices] if seeds is not None else None)
            values=sample_plans(replica.draft,[tasks[j] for j in indices],generators=generators,**kwargs)
            return indices,values,([g.get_state() for g in generators] if generators is not None else [None]*len(indices))
    with ThreadPoolExecutor(max_workers=len(replicas)) as executor:
        jobs=[executor.submit(run,i,indices) for i in range(len(replicas)) if (indices:=[j for j,d in enumerate(assignment) if d==i])]
        for job in jobs:
            indices,values,states=job.result()
            for j,value,state in zip(indices,values,states):results[j]=value;rng_states[j]=state
    return results,rng_states


def evaluation_rank(result,selection='three_star_first'):
    """Select a policy by attack reliability; episode reward ordering is separate."""
    if selection=='three_star_first_no_time':return (result['three_star_rate'],result['mean_stars'],result['mean_damage'])
    times=[r['remaining'] for r in result['results'] if r['stars']==3]
    rank=(result['mean_stars'],result['mean_damage'],sum(times)/max(1,len(times)))
    return (result['three_star_rate'],*rank) if selection=='three_star_first' else rank


def evaluation_progress(result,selection):
    return result['three_star_rate'] if selection in ('three_star_first','three_star_first_no_time') else result['mean_score']



def summarize_army_diversity(plans):
    """Describe sampled plans without changing sampling or rewarding diversity."""
    if not plans:return dict(cases=0,unique_plans=0,dominant_fraction=0.,entropy=0.)
    def key(plan):
        normalized=dict(plan)
        for group in ('army','spells','heroes','reinforcements','equipment','hero_modes','pets'):
            if group in normalized:
                normalized[group]=sorted(normalized[group],key=lambda x:json.dumps(x,sort_keys=True,separators=(',',':')))
        return json.dumps(normalized,sort_keys=True,separators=(',',':'))
    counts=Counter(key(p) for p in plans);total=len(plans)
    return dict(cases=total,unique_plans=len(counts),dominant_fraction=max(counts.values())/total,
                entropy=-sum((n/total)*math.log(n/total) for n in counts.values()))


def training_has_plateaued(progress,window=0,minimum_gain=.01):
    """Optional second stop signal: two windows of actual training outcomes."""
    if window==0:return True  # Preserve historical configurations.
    if window<1 or minimum_gain<0:raise ValueError('Invalid training plateau settings')
    if len(progress)<2*window:return False
    def rate(rows):return sum(r['three_stars'] for r in rows)/sum(r['cases'] for r in rows)
    return rate(progress[-window:])-rate(progress[-2*window:-window])<=minimum_gain


def random_full_plan(s,p,rng):
    b=DraftBuilder(s,p)
    for _ in range(sum(p['capacities'].values())+4*p['capacities']['hero_slots']+2):
        o=b.observation();available=[i for i,r in enumerate(o['resources']) if r['draft_group']!='finish']
        ri=rng.choice(available) if available else 0
        mask=o['resources'][ri]['count_mask'];ci=max(i for i,v in enumerate(mask) if v)
        b.apply(o,dict(resource=ri,count_index=ci))
        if b.done:return b.plan()
    raise RuntimeError('Random full composition bound exceeded')


def train(config,directory,catalog,device='auto',resume=False):
    attack_policy=config.get('attack_policy',ATTACK_POLICY)
    fixed=config.get('fixed_attack')
    entity_set=config.get('architecture')=='entity-set'
    typed_input=config.get('input_encoding','legacy')=='typed-entities-v1'
    if typed_input and not fixed and not entity_set:raise ValueError('Typed v1 requires a fixed compiled army')
    if entity_set and (not typed_input or config.get('recurrent',True) or not config.get('free_army_grouped',False) or not config.get('training_devices')):
        raise ValueError('Entity set needs typed input, current-state policy, free-army groups and multi-GPU learner')
    if config.get('free_army_grouped',False) and config.get('warmup_updates',0):raise ValueError('Free-army grouped GRPO requires no random-army warmup')
    input_manifest=None
    if typed_input:
        from coc_battle.entity_schema import registry_manifest
        input_manifest=registry_manifest()
    entity_protocol=(dict(policy='coc-entity-set-policy-v2',draft='coc-entity-set-draft-v2',
                          battle='coc-entity-set-battle-v2',registry_sha256=input_manifest['sha256'])
                     if entity_set else None)
    if fixed:
        from coc_battle import validate_attack_options,validate_army_plan
        fixed_profile=validate_attack_options(fixed['profile'])
        fixed_plan=validate_army_plan(fixed['plan'],fixed_profile)
        if any(r['entry']['townhall']!=fixed_profile['townhall_level'] for r in catalog['eligible']):
            raise ValueError('Fixed-army anchor catalog must match its declared town hall')
    def task(item,seed):
        scenario,profile=task_from_record(item,seed)
        if config.get('free_army_grouped',False):
            if 'profile' not in item:raise ValueError('Free-army catalog requires its prepared profile')
            profile=deepcopy(item['profile'])
        if 'attacker_hero_modes' in config:
            scenario.setdefault('attacker', {})['hero_modes'] = deepcopy(config['attacker_hero_modes'])
        scenario["policy_native_positions"]=config.get("native_positions",False)
        scenario["policy_position_subdivisions"]=config.get("position_subdivisions",1)
        if typed_input:scenario['policy_input_encoding']='typed-entities-v1'
        if entity_set:scenario.update(policy_entity_set_current=True,policy_entity_set_draft=True)
        if config.get("wait_ticks"):scenario["policy_wait_ticks"]=config["wait_ticks"]
        return scenario,deepcopy(fixed_profile) if fixed else profile
    device=resolve_model_device(device)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if resume:
        previous=torch.load(directory/'latest.pt',map_location='cpu',weights_only=False)
        if entity_set and previous.get('entity_set_protocol')!=entity_protocol:
            raise ValueError('Entity-set protocol mismatch; use a new run or an explicit migration')
        if previous.get('attack_policy')!=attack_policy:
            raise ValueError('Attack level policy changed; start a new run with initial_checkpoint to preserve comparable evaluation history')
        if previous['config'].get('fixed_attack')!=config.get('fixed_attack'):raise ValueError('Fixed army/profile changed during resume')
        if previous['config'].get('native_positions',False)!=config.get('native_positions',False):raise ValueError('Native coordinate action space changed during resume')
        if previous['config'].get('position_subdivisions',1)!=config.get('position_subdivisions',1):raise ValueError('Position action space changed during resume')
        if previous['config'].get('wait_ticks',[8])!=config.get('wait_ticks',[8]):raise ValueError('WAIT action space changed during resume')
        from coc_battle.spatial import SCHEMA,NATIVE_SCHEMA
        OBSERVATION_SCHEMA=NATIVE_SCHEMA if config.get("native_positions",False) else SCHEMA
        if previous.get('observation_schema')!=OBSERVATION_SCHEMA:raise ValueError('Observation coordinate schema changed; use weights as initialization in a new run')
        del previous
    torch.set_num_threads(1);torch.manual_seed(config['seed']);random.seed(config['seed'])
    # Keep single-state acting and batched training convolutions at FP32 precision.
    torch.backends.cudnn.allow_tf32=False
    if entity_set:
        from .entity_set_policy import EntitySetPolicy
        model=EntitySetPolicy(native_positions=config.get('native_positions',False),layers=config.get('entity_layers',2),query_chunk=config.get('entity_query_chunk',2048)).to(device)
    else:
        model=SharedSpatialPolicy(recurrent=config['recurrent'],map_channels=config.get('map_channels',64),
            residual_blocks=config.get('residual_blocks',2),architecture=config.get('architecture','baseline'),public_combat_stats=config.get('public_combat_stats',False),resource_map_attention=config.get('resource_map_attention',False),decision_capacity=config.get('decision_capacity',0),wait_gate=config.get('wait_gate',False),tactical_context=config.get('tactical_context',False),tactical_categories=config.get('tactical_categories',False),public_directions=config.get('public_directions',False),native_positions=config.get('native_positions',False),input_encoding=config.get('input_encoding','legacy'),memory_architecture=config.get('memory_architecture','gru'),memory_context=config.get('memory_context',128)).to(device)
    learner_class=SharedPPOLearner;learner_extra={}
    if config.get('training_devices'):
        from .multigpu_grpo import MultiGPUGroupLearner
        learner_class=MultiGPUGroupLearner;learner_extra={'devices':config['training_devices'], 'include_draft':config.get('free_army_grouped',False)}
    learner=learner_class(model,**learner_extra,learning_rate=config['lr'],backbone_learning_rate=config['lr']/3,
        epochs=config.get('ppo_epochs',3),minibatch_episodes=config.get('minibatch_episodes',8),
        entropy=config.get('entropy',.003),advantage_method=config['advantage'],
        gae_lambda=config.get('gae_lambda',.995),draft_advantage_method=config.get('draft_advantage'),
        critic_target=config.get('critic_target','mc'),target_kl=config.get('target_kl',.025),adaptive_kl=config.get('adaptive_kl',False))
    if config.get('initial_checkpoint') and not resume:
        initial_weights=torch.load(config['initial_checkpoint'],map_location='cpu',weights_only=False)
        if config.get('initial_optimizer',False) and (initial_weights.get('entity_set_protocol')!=entity_protocol or initial_weights.get('attack_policy')!=attack_policy):
            raise ValueError('Optimizer initialization requires matching entity protocol and attack policy')
        if config.get('initialization')=='baseline-residual':
            from .model_initialization import initialize_baseline_residual
            initialization=initialize_baseline_residual(model,initial_weights['model'])
            write(directory/'initialization.json',initialization)
        else:model.load_state_dict(initial_weights['model'])
        if config.get('initial_optimizer',False):
            learner.optimizer.load_state_dict(initial_weights['optimizer'])
    if config.get('initialization')=='baseline-residual':
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config['seed'])
            reference=SharedSpatialPolicy(recurrent=config['recurrent'],map_channels=config.get('map_channels',64),residual_blocks=config.get('residual_blocks',2))
            baseline_cpu_rng=torch.get_rng_state()
            del reference
        torch.set_rng_state(baseline_cpu_rng)
    best_rank=None;training_progress=[]
    start=0;cursor=0;battles=0;best=-math.inf;progress_anchor=-math.inf;patience=0;history=[];seen=set();began=time.monotonic()
    source_root=Path(__file__).resolve().parents[1]
    runtime_path=directory.parent/'runtime-settings.json'
    runtime_settings=json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
    recurrent_runtime=directory.parent/'recurrent-runtime-settings.json'
    if config['recurrent'] and recurrent_runtime.exists():
        runtime_settings['recurrent_training']=json.loads(recurrent_runtime.read_text())
        learner.vectorized_recurrent=runtime_settings['recurrent_training'].get('vectorized_updates',False)
        if learner.vectorized_recurrent:
            audit=json.loads((directory.parent/runtime_settings['recurrent_training']['audit']).read_text())
            if not audit.get('passed') or not audit.get('accepted_for_production'):raise RuntimeError('Recurrent replay optimization is not validated')
    if not config['recurrent']:
        learner.feedforward_window=runtime_settings.get('feedforward_windows',{}).get(directory.name,64)
        if learner.feedforward_window!=64:
            audit=json.loads((directory.parent/'feedforward-window-deployment-audit.json').read_text())
            if not audit.get('passed') or audit.get('approved',{}).get(directory.name)!=learner.feedforward_window:raise RuntimeError('Compute window not validated for this run')
    learner.numeric_replay=runtime_settings.get('numeric_replay',False)
    if learner.numeric_replay:
        audit=json.loads((directory.parent/'numeric-replay-training-audit.json').read_text())
        if not audit.get('passed') or not any(r['recurrent']==config['recurrent'] and r.get('accepted') for r in audit['reports']):raise RuntimeError('Numeric replay optimization not validated for this policy')
    model.backbone.deduplicate_draft=runtime_settings.get('deduplicate_draft_training',False) and (not config['recurrent'] or runtime_settings.get('deduplicate_draft_training_recurrent',False))
    runtime_settings.update(config.get('runtime_overrides',{}))
    if entity_set and hasattr(learner,'replicas'):
        learner.feedforward_window=int(runtime_settings.get('training_compute_window',16))
    if entity_set:learner.numeric_replay=bool(runtime_settings.get('numeric_replay',False))
    rollout_workers=int(runtime_settings.get('rollout_workers',1))
    sources=list((source_root/'training').glob('*.py'))+list((source_root/'coc_battle').glob('*.py'))
    sources += [source_root/'coc_battle/entity_registry_v1.json']
    sources += list((source_root/'native-engine-research').glob('*.py'))
    sources += [source_root/name for name in ('tools/host_bionic_service.py','tools/probe_host_bionic.py',
        'native-engine-research/host_bionic_component.c','tools/run_layout_study.py','tools/fork_layout_run.py',
        'tools/select_study_policy.py','tools/audit_layout_study.py','tools/current_best_policy.py')]
    source_contents={str(p.relative_to(source_root)):p.read_bytes() for p in sources}
    source_hashes={name:hashlib.sha256(data).hexdigest() for name,data in source_contents.items()}
    revision=hashlib.sha256(json.dumps(source_hashes,sort_keys=True).encode()).hexdigest()
    snapshots=directory.parent/'source-snapshots';snapshots.mkdir(exist_ok=True)
    snapshot=snapshots/(revision+'.zip')
    if not snapshot.exists():
        temporary=snapshots/(revision+'.'+uuid.uuid4().hex+'.tmp')
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            for name,data in source_contents.items():archive.writestr(name,data)
        temporary.replace(snapshot)
    from coc_battle.attack_configuration import SCHEMA as CONFIGURATION_SCHEMA
    manifest=dict(config=config,device=str(device),parameters=model.parameter_counts(),attack_policy=attack_policy,attack_configuration_schema=CONFIGURATION_SCHEMA,typed_input_registry=input_manifest,entity_set_protocol=entity_protocol,
        source_sha256=source_hashes,source_revision=revision,source_snapshot=str(snapshot),timestamp=time.time(),process_id=os.getpid(),
        runtime_settings=runtime_settings,catalog_summary=catalog['summary'],reward=('native stars/damage; no time bonus v3' if config.get('reward_mode')=='terminal_no_time' else config.get('reward_mode','terminal')+' native stars/damage/time v2'),
        stop=(f"Fixed budget {config['maximum_updates']} updates; no convergence claim" if config.get('maximum_updates') else 'all training layouts visited; minimum updates; validation plateau patience; no fixed maximum'),
        storage='compact complete action/result journals; native engine unchanged; no all-tick binary journal in this sweep')
    write(directory/'manifest.json',manifest)
    with (directory/'manifest-history.jsonl').open('a') as stream:stream.write(json.dumps(manifest)+'\n')
    if resume:
        state=torch.load(directory/'latest.pt',map_location='cpu',weights_only=False)
        # Sampling concurrency is a runtime choice; all learning/task settings
        # must still match the checkpoint exactly.
        old_config=deepcopy(state['config']);new_config=deepcopy(config)
        for candidate in (old_config,new_config):
            runtime=candidate.get('runtime_overrides',{})
            for key in ('rollout_workers','inference_max_batch','inference_wait_seconds','compact_transport','multi_gpu_inference','multi_gpu_draft','training_compute_window'):
                runtime.pop(key,None)
        if new_config.pop('allow_batch_schedule_change',False):
            old_config.pop('allow_batch_schedule_change',None)
            for key in ('batch_battles','repeats','minimum_updates','maximum_updates','evaluate_every','greedy_every','townhall_shuffle_seed','training_devices','townhall_balanced','evaluation_selection','eval_cases','validation_fixed_subset','evaluation_grouped_waves','lr','reward_mode','selection','evaluation_revision'):
                old_config.pop(key,None);new_config.pop(key,None)
        if old_config!=new_config:raise ValueError('Resume config mismatch')
        model.load_state_dict(state['model']);learner.optimizer.load_state_dict(state['optimizer'])
        if state['config'].get('lr')!=config['lr']:
            for group,rate in zip(learner.optimizer.param_groups,[config['lr']/3,config['lr']]):group['lr']=rate
        best_rank=state.get('best_rank');training_progress=state.get('training_progress',[])
        progress_anchor=state.get('progress_anchor',state['best'])
        learner.version=start=state['version'];cursor=state['cursor'];battles=state['battles'];best=state['best'];patience=state['patience'];history=state['history'];seen=set(state['seen'])
        sampling_changed=state['config'].get('townhall_balanced',False)!=config.get('townhall_balanced',False)
        evaluation_changed=(state['config'].get('evaluation_selection','balanced')!=config.get('evaluation_selection','balanced') or state['config'].get('eval_cases')!=config.get('eval_cases') or state['config'].get('validation_fixed_subset',False)!=config.get('validation_fixed_subset',False) or state['config'].get('reward_mode')!=config.get('reward_mode') or state['config'].get('selection')!=config.get('selection') or state['config'].get('evaluation_revision')!=config.get('evaluation_revision'))
        if (state['config'].get('reward_mode')=='terminal' and config.get('reward_mode')=='terminal_no_time'
            and state['config'].get('selection')=='three_star_first' and config.get('selection')=='three_star_first_no_time'):
            # Removing a time-only tie break does not require replaying unchanged
            # star/damage validation outcomes or discarding their history.
            evaluation_changed=any(state['config'].get(k)!=config.get(k) for k in ('evaluation_selection','eval_cases','validation_fixed_subset'))
            if best_rank is not None:
                best_rank=tuple(best_rank[:3]);best=2*best_rank[1]+best_rank[2]/100
        if sampling_changed:cursor=0;seen=set()
        torch.set_rng_state(state['cpu_rng']);random.setstate(state['python_rng'])
        if device.type=='cuda' and state.get('cuda_rng') is not None:torch.cuda.set_rng_state(state['cuda_rng'],device)
        for name,rng in state.get('cuda_rng_by_device',{}).items():torch.cuda.set_rng_state(rng,torch.device(name))
    draft_kwargs={key:config.get(key,default) for key,default in
        [('minimum_army_fraction',0.),('minimum_spell_fraction',0.),('require_heroes',False)]}
    metrics=(directory/'metrics.jsonl').open('a',buffering=1)
    journal=gzip.open(directory/'episodes.jsonl.gz','at',compresslevel=1)
    def event(kind,**kw):
        row=dict(event=kind,version=learner.version,timestamp=time.time(),process_id=os.getpid(),elapsed=time.monotonic()-began,**kw)
        metrics.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
    def status(state):
        write(directory/'status.json',dict(state=state,updates=learner.version,battles=battles,
            best_score=best if math.isfinite(best) else None,best_rank=best_rank,
            selection=config.get('selection'),patience=patience,unique_train_layouts=len(seen)))
    def checkpoint(name='latest.pt'):
        from coc_battle.spatial import SCHEMA,NATIVE_SCHEMA
        OBSERVATION_SCHEMA=NATIVE_SCHEMA if config.get("native_positions",False) else SCHEMA
        state=dict(schema='layout-shared-ppo-v1',observation_schema=OBSERVATION_SCHEMA,attack_configuration_schema=CONFIGURATION_SCHEMA,typed_input_registry=input_manifest,entity_set_protocol=entity_protocol,attack_policy=attack_policy,model=model.state_dict(),optimizer=learner.optimizer.state_dict(),
            config=config,version=learner.version,source_revision=revision,runtime_settings=runtime_settings,cursor=cursor,battles=battles,best=best,best_rank=best_rank,progress_anchor=progress_anchor,patience=patience,
            history=history,training_progress=training_progress,seen=sorted(seen),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,python_rng=random.getstate(),
            cuda_rng_by_device={name:torch.cuda.get_rng_state(torch.device(name)) for name in config.get('training_devices',[])} if runtime_settings.get('multi_gpu_inference',False) else {})
        tmp=directory/(name+'.tmp');torch.save(state,tmp);tmp.replace(directory/name)
    def sample(env,item,seed,plan=None,label='train'):
        nonlocal battles
        s,p=task(item,seed)
        if fixed:plan,ds=deepcopy(fixed_plan),[]
        elif plan is None:plan,ds=sample_plan(model.draft,s,p,**draft_kwargs)
        else:ds=[]
        e,cs=episode(env,s,p,plan,model.combat,version=learner.version,layout_id=item['entry']['id'],label=label,reward_mode=config.get('reward_mode','terminal'))
        record_episode(e,item,label);return e,cs,ds
    def record_episode(e,item,label):
        nonlocal battles
        battles+=1;journal.write(json.dumps(e,separators=(',',':'))+'\n');journal.flush()
        event('episode',layout_id=e['layout_id'],townhall=item['entry']['townhall'],label=label,
            timings=e.get('timings',{}),timing_calls=e.get('timing_calls',{}),
            reward_mode=e.get('reward_mode','terminal'),reward_sum_error=e.get('reward_sum_error'),nonzero_rewards=e.get('nonzero_rewards'),
            **{k:e[k] for k in ('score','damage','stars','remaining','population','decisions','rejected_commands','wall_seconds')})
        status('collecting' if label=='train' else 'evaluating-'+label)
    def evaluate(env,split,full=False,greedy=False):
        cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None;py=random.getstate();results=[]
        cases=([r for r in catalog['eligible'] if r['split']==split] if full and not (split=='validation' and config.get('validation_fixed_subset',False)) else (select_proportional_cases(catalog,split,config['eval_cases'],config['seed']) if config.get('evaluation_selection')=='train_proportional' else select_cases(catalog,split,config['eval_cases'])))
        if runtime_settings.get('multi_gpu_inference',False):
            for replica in learner.replicas[1:]:replica.load_state_dict(model.state_dict())
        if not greedy:cases=[item for item in cases for _ in range(config.get('eval_repeats',1))]
        try:
            parallel=runtime_settings.get('parallel_evaluation',False) and isinstance(pool,ProcessRollouts)
            if parallel:
                planned=[]
                if not fixed and runtime_settings.get('batched_draft',False):
                    seeds=[(71000 if split=='validation' else 91000)+i for i in range(len(cases))]
                    tasks=[task(item,seed) for item,seed in zip(cases,seeds)]
                    wave_size=rollout_workers if config.get('evaluation_grouped_waves',False) else max(1,len(cases))
                    draft_replicas=learner.replicas if runtime_settings.get('multi_gpu_draft',False) else [model]
                    assignment=[min((i%wave_size)*len(draft_replicas)//wave_size,len(draft_replicas)-1) for i in range(len(cases))]
                    draft_began=time.monotonic()
                    drafted,rng_states=sample_device_drafts(draft_replicas,tasks,assignment,seeds=seeds,greedy=greedy,**draft_kwargs)
                    planned=[(item,s,p,plan,rng) for item,(s,p),(plan,_),rng in zip(cases,tasks,drafted,rng_states)]
                    event('evaluation_draft_sampler',cases=len(cases),seconds=time.monotonic()-draft_began,device_plans={str(replica.device):assignment.count(i) for i,replica in enumerate(draft_replicas)})
                else:
                    for i,item in enumerate(cases):
                        seed=(71000 if split=='validation' else 91000)+i
                        torch.manual_seed(seed);random.seed(seed)
                        scenario,profile=task(item,seed)
                        plan=deepcopy(fixed_plan) if fixed else sample_plan(model.draft,scenario,profile,greedy=greedy,**draft_kwargs)[0]
                        planned.append((item,scenario,profile,plan,torch.cuda.get_rng_state(device) if device.type=='cuda' else torch.get_rng_state()))
                evaluation_began=time.monotonic()
                wave_size=rollout_workers if config.get('evaluation_grouped_waves',False) else max(1,len(planned))
                device_count=len(learner.devices) if runtime_settings.get('multi_gpu_inference',False) else 1
                before_inference=pool.actor.stats()
                for first in range(0,len(planned),wave_size):
                    wave=planned[first:first+wave_size]
                    futures=[pool.submit(s,p,plan,version=learner.version,layout_id=item['entry']['id'],label=split+'-greedy' if greedy else split,
                        inference_rng_state=rng_state,reward_mode=config.get('reward_mode','terminal'),greedy=greedy,
                        **({'device_index':min(i*device_count//wave_size,device_count-1)} if config.get('evaluation_grouped_waves',False) else {})) for i,(item,s,p,plan,rng_state) in enumerate(wave)]
                    for (item,_,_,_,_),future in zip(wave,futures):
                        e,_=future.result();record_episode(e,item,e['label'])
                        results.append({k:e[k] for k in ('layout_id','score','stars','damage','remaining','population','rejected_commands')})
                after_inference=pool.actor.stats()
                device_requests={k:v-before_inference.get('inference_device_requests',{}).get(k,0) for k,v in after_inference.get('inference_device_requests',{}).items()}
                event('evaluation_devices',split=split,cases=len(cases),wave_size=wave_size,device_requests=device_requests)
                event('evaluation_sampler',split=split,greedy=greedy,cases=len(cases),seconds=time.monotonic()-evaluation_began,workers=rollout_workers)
            else:
                if greedy:raise ValueError('Greedy study evaluation requires the process sampler')
                for i,item in enumerate(cases):
                    seed=(71000 if split=='validation' else 91000)+i
                    torch.manual_seed(seed);random.seed(seed)
                    e,_,_=sample(env,item,seed,label=split)
                    results.append({k:e[k] for k in ('layout_id','score','stars','damage','remaining','population','rejected_commands')})
        finally:
            torch.set_rng_state(cpu);random.setstate(py)
            if device.type=='cuda':torch.cuda.set_rng_state(cuda,device)
        result=dict(mean_score=sum(r['score'] for r in results)/len(results),mean_stars=sum(r['stars'] for r in results)/len(results),
            mean_damage=sum(r['damage'] for r in results)/len(results),three_star_rate=sum(r['stars']==3 for r in results)/len(results),
            cases=len(results),results=results)
        if config.get('townhall_balanced',False) or config.get('evaluation_selection')=='train_proportional':
            layouts={r['entry']['id']:r['entry']['townhall'] for r in catalog['eligible']}
            groups={}
            for row in results:groups.setdefault(layouts[row['layout_id']],[]).append(row)
            result['by_townhall']={str(th):dict(cases=len(rows),mean_stars=sum(r['stars'] for r in rows)/len(rows),
                mean_damage=sum(r['damage'] for r in rows)/len(rows),three_star_rate=sum(r['stars']==3 for r in rows)/len(rows)) for th,rows in sorted(groups.items())}
            result['townhall_macro']={key:sum(v[key] for v in result['by_townhall'].values())/len(result['by_townhall'])
                                     for key in ('mean_stars','mean_damage','three_star_rate')}
        evaluation_name=split+'-greedy' if greedy else split
        write(directory/f'{evaluation_name}-{learner.version:04d}.json',result)
        event(evaluation_name,**{k:v for k,v in result.items() if k!='results'});return result
    try:
        with ExitStack() as stack:
            cpu_backend=runtime_settings.get('backend','android')
            backend=runtime_settings.get('battle_backend','auto')
            host_service=stack.enter_context(HostBionicService()) if cpu_backend=='host-bionic' or backend=='host-bionic' else None
            guest=runtime_settings.get('guests',{}).get(str(device),{})
            env=stack.enter_context(HeadlessBattle(guest.get('serial','emulator-5580'),frida_address=guest.get('frida_address'),
                backend=backend,device=device,host_service=host_service,policy_observer=True,reuse_runtime=True,max_resident_episodes=96))
            sampler_class=ProcessRollouts if runtime_settings.get('sampler')=='process' and env.backend!='gpu' else ParallelRollouts
            sampler_kwargs={'packed_observations':runtime_settings.get('packed_inference_observations',False),
                            'packed_trajectories':learner.numeric_replay,
                            'precompute_tactical_context':config.get('tactical_context',False),
                            'delta_transport':runtime_settings.get('delta_transport',False),
                            'direct_delta':runtime_settings.get('direct_delta',False),
                            'compact_transport':runtime_settings.get('compact_transport',False)} if sampler_class is ProcessRollouts else {}
            if runtime_settings.get('multi_gpu_inference',False):
                if not entity_set or sampler_class is not ProcessRollouts or not hasattr(learner,'replicas'):
                    raise ValueError('Multi-GPU inference requires entity-set process rollouts and multi-GPU learner')
                sampler_kwargs['inference_models']=[replica.combat for replica in learner.replicas]
            pool=stack.enter_context(sampler_class(model.combat,env,workers=rollout_workers,**sampler_kwargs,
                max_batch=runtime_settings.get('inference_max_batch',32),
                wait_seconds=runtime_settings.get('inference_wait_seconds',.002))) if rollout_workers>1 else None
            if not resume:
                status('initial-evaluation');initial=evaluate(env,'validation');best=initial['mean_score']
                progress_anchor=evaluation_progress(initial,config.get('selection'));history.append(dict(version=0,**initial))
                if config.get('selection') in ('native_lexicographic','three_star_first','three_star_first_no_time'):
                    best_rank=evaluation_rank(initial,config['selection'])
                if config.get('greedy_every'):evaluate(env,'validation',greedy=True)
                checkpoint('initial.pt');checkpoint('best.pt');checkpoint()
            elif evaluation_changed:
                event('evaluation_protocol_change',selection=config.get('evaluation_selection'))
                status('evaluation-baseline-change');initial=evaluate(env,'validation');best=initial['mean_score']
                best_rank=evaluation_rank(initial,config['selection']) if config.get('selection') in ('native_lexicographic','three_star_first','three_star_first_no_time') else None
                progress_anchor=evaluation_progress(initial,config.get('selection'));patience=0
                history.append(dict(version=learner.version,**initial));checkpoint('best.pt');checkpoint()
            update=start
            while True:
                status('training')
                if runtime_settings.get('multi_gpu_inference',False):
                    for replica in learner.replicas[1:]:replica.load_state_dict(model.state_dict())
                warmup=update<config['warmup_updates'];entries=[];scores=[];ratios=[];compositions=[];rejected=0;train_three_stars=0
                independent=config.get('free_army_grouped',False) and not warmup
                if independent and (fixed or config['advantage']!='grpo' or config['repeats']<2 or config['batch_battles']%config['repeats']):
                    raise ValueError('Independent army groups require free army, GRPO, and divisible batch size')
                repeats=1 if warmup or independent else config['repeats'];plans=config['batch_battles']//repeats
                event('batch_start',phase='warmup' if warmup else 'joint',unique_plans=plans,physical_battles=plans*repeats)
                collection_began=time.monotonic();planned=[]
                sampler_before=pool.actor.stats() if pool else {}
                for plan_index in range(plans):
                    if not independent or plan_index%config['repeats']==0:
                        chooser=townhall_balanced_training_case if config.get('townhall_balanced',False) else training_case
                        if config.get('townhall_balanced',False):
                            item=chooser(catalog,cursor,shuffle_seed=config.get('townhall_shuffle_seed'))
                        else:item=chooser(catalog,cursor,seed=config['seed'])
                        seed=200000+cursor;cursor+=1;seen.add(item['entry']['id'])
                    s,p=task(item,seed)
                    if fixed:plan,ds=deepcopy(fixed_plan),[]
                    elif warmup:plan=random_full_plan(s,p,random);ds=[]
                    elif runtime_settings.get('batched_draft',False):plan,ds=None,None
                    else:plan,ds=sample_plan(model.draft,s,p,**draft_kwargs)
                    planned.append((item,seed,s,p,plan,ds))
                if not fixed and not warmup and runtime_settings.get('batched_draft',False):
                    draft_began=time.monotonic()
                    tasks=[(s,p) for item,seed,s,p,plan,ds in planned]
                    cache_features=runtime_settings.get('cached_draft_features',False) and (not config['recurrent'] or runtime_settings.get('cached_draft_features_recurrent',False))
                    if independent and runtime_settings.get('multi_gpu_draft',False):
                        assignment=[(i//config['repeats'])%len(learner.devices) for i in range(len(tasks))]
                        drafted,_=sample_device_drafts(learner.replicas,tasks,assignment,cache_features=cache_features,**draft_kwargs)
                        draft_devices={str(learner.devices[i]):assignment.count(i) for i in range(len(learner.devices))}
                    else:
                        drafted=sample_plans(model.draft,tasks,cache_features=cache_features,**draft_kwargs);draft_devices={str(device):len(tasks)}
                    planned=[(item,seed,s,p,plan,ds) for (item,seed,s,p,_,_),(plan,ds) in zip(planned,drafted)]
                    event('draft_sampler',plans=plans,seconds=time.monotonic()-draft_began,batched=True,device_plans=draft_devices)
                futures=([[pool.submit(s,p,plan,version=learner.version,layout_id=item['entry']['id'],reward_mode=config.get('reward_mode','terminal'),**({'device_index':(i//config['repeats'])%len(learner.devices)} if independent and runtime_settings.get('multi_gpu_inference',False) and config.get('group_device_affinity',False) else {})) for _ in range(repeats)]
                    for i,(item,seed,s,p,plan,ds) in enumerate(planned)] if pool else None)
                for index,(item,seed,s,p,plan,ds) in enumerate(planned):
                    if pool:
                        samples=[]
                        for future in futures[index]:
                            e,cs=future.result();record_episode(e,item,'train');samples.append((e,cs,[]))
                    else:samples=[sample(env,item,seed,plan=plan) for _ in range(repeats)]
                    if ds:ds[-1]['reward']=sum(e['score'] for e,_,_ in samples)/repeats
                    for e,cs,_ in samples:
                        entry=dict(version=learner.version,draft=ds,combat=cs)
                        if independent and config.get('group_device_affinity',False):entry['device_group']=(index//config['repeats'])%len(learner.devices)
                        entries.append(entry);scores.append(e['score']);compositions.append(e['plan']);train_three_stars+=int(e['stars']==3)
                        ratios.append(e['population']/p['capacities']['army_housing']);rejected+=e['rejected_commands']
                if config['advantage']=='grpo':
                    from .group_relative import group_advantages
                    group_size=config['repeats'] if independent else repeats
                    if group_size<2 or (not fixed and not independent):raise ValueError('GRPO requires grouped rollouts')
                    groups=[]
                    for first in range(0,len(entries),group_size):
                        values,diagnostic=group_advantages(scores[first:first+group_size])
                        for entry,value in zip(entries[first:first+group_size],values):entry['group_advantage']=value
                        groups.append(diagnostic)
                    event('group_relative',groups=len(groups),group_size=group_size,zero_variance_groups=sum(g['zero_variance'] for g in groups),mean_reward_std=sum(g['std'] for g in groups)/len(groups),critic_used=False)
                collection_seconds=time.monotonic()-collection_began
                if independent:event('army_diversity',**summarize_army_diversity(compositions))
                if pool:
                    sampler_stats=pool.actor.stats()
                    sampler_stats['max_inference_batch_lifetime']=sampler_stats.pop('max_inference_batch')
                    for key in ('inference_requests','inference_batches','inference_seconds'):
                        sampler_stats[key]-=sampler_before[key]
                    if 'inference_device_requests' in sampler_stats:
                        sampler_stats['inference_device_requests']={k:v-sampler_before.get('inference_device_requests',{}).get(k,0) for k,v in sampler_stats['inference_device_requests'].items()}
                    sampler_stats['mean_inference_batch']=sampler_stats['inference_requests']/max(1,sampler_stats['inference_batches'])
                    event('sampler',workers=rollout_workers,collection_seconds=collection_seconds,backend=env.backend,
                        sampler=runtime_settings.get('sampler','thread'),
                        battles_per_minute=60*plans*repeats/collection_seconds,**sampler_stats)
                if update<config.get('critic_calibration_updates',0):
                    calibration=learner.calibrate_combat_value(entries);update+=1
                    event('critic_calibration',**calibration,collection_seconds=collection_seconds)
                    checkpoint();continue
                status('updating');update_began=time.monotonic();stats=learner.update(entries);stats['optimizer_seconds']=time.monotonic()-update_began;update+=1
                training_progress.append(dict(version=update,three_stars=train_three_stars,cases=len(scores)))
                event('update',train_three_star_rate=train_three_stars/len(scores),**{k:v for k,v in stats.items() if k!='version'},train_score=sum(scores)/len(scores),
                    collection_seconds=collection_seconds,battles_per_minute=60*plans*repeats/collection_seconds,rollout_workers=rollout_workers,
                    population_ratio=sum(ratios)/len(ratios),rejected_commands=rejected,
                    critic_loss=stats.get('combat',{}).get('value_loss',0),unique_train_layouts=len(seen))
                if update%config['evaluate_every']==0 or (config.get('maximum_updates') is not None and update>=config['maximum_updates']):
                    result=evaluate(env,'validation');history.append(dict(version=update,**result))
                    if config.get('selection') in ('native_lexicographic','three_star_first','three_star_first_no_time'):
                        rank=evaluation_rank(result,config['selection'])
                        improved=best_rank is None or rank>tuple(best_rank)
                        if improved:best_rank=rank;best=result['mean_score']
                    else:
                        improved=result['mean_score']>best
                        best=max(best,result['mean_score'])
                    progress=evaluation_progress(result,config.get('selection'))
                    if progress>progress_anchor+config['minimum_gain']:
                        progress_anchor=progress;patience=0
                    else:patience+=1
                    if improved:checkpoint('best.pt')
                    coverage=len(seen)==sum(r['split']=='train' for r in catalog['eligible'])
                    screening_limit=config.get('maximum_updates')
                    reached_limit=screening_limit is not None and update>=screening_limit
                    train_plateau=training_has_plateaued(training_progress,config.get('training_plateau_window',0),config.get('training_plateau_minimum_gain',.01))
                    if reached_limit or (update>=config['minimum_updates'] and patience>=config['patience'] and coverage and train_plateau):
                        checkpoint();status('evaluating-best')
                        chosen=directory/'best.pt'
                        if not chosen.exists():chosen=directory/'initial.pt'
                        state=torch.load(chosen,map_location='cpu',weights_only=False)
                        initial_state=torch.load(directory/'initial.pt',map_location='cpu',weights_only=False)
                        model.load_state_dict(initial_state['model'])
                        event('evaluation_checkpoint',checkpoint='initial.pt',selected_version=0)
                        initial_test={} if config.get('skip_test',False) else evaluate(env,'test',full=True)
                        write(directory/'initial-test.json',initial_test)
                        model.load_state_dict(state['model'])
                        event('selected_checkpoint',checkpoint=str(chosen),selected_version=state['version'])
                        # Full validation audits the selected checkpoint beyond
                        # the fixed balanced subset used to monitor convergence.
                        final_validation=evaluate(env,'validation',full=True)
                        final_greedy=evaluate(env,'validation',full=True,greedy=True) if config.get('greedy_every') else {}
                        test={} if config.get('skip_test',False) else evaluate(env,'test',full=True)
                        result=dict(state='screening_budget' if reached_limit else 'validation_plateau',updates=update,battles=battles,best_score=best,
                            patience=patience,unique_train_layouts=len(seen),initial_score=history[0]['mean_score'],
                            best_checkpoint=str(chosen),selected_version=state['version'],
                            full_validation={k:v for k,v in final_validation.items() if k!='results'},
                            full_validation_greedy={k:v for k,v in final_greedy.items() if k!='results'},
                            initial_test={k:v for k,v in initial_test.items() if k!='results'},
                            test={k:v for k,v in test.items() if k!='results'},config=config,
                            convergence='Fixed screening budget; no convergence claim' if reached_limit else ('Validation plateau plus training-rate plateau' if config.get('training_plateau_window',0) else 'validation score no material improvement for configured consecutive evaluations after full training-layout coverage'),
                            wall_seconds=time.monotonic()-began)
                        write(directory/'summary.json',result);write(directory/'status.json',result);event('complete',summary=result);return result
                if config.get('greedy_every') and update%config['greedy_every']==0:evaluate(env,'validation',greedy=True)
                checkpoint();status('training')
    except BaseException:
        write(directory/'failure.json',dict(traceback=traceback.format_exc(),battles=battles,updates=learner.version));status('failed');raise
    finally:metrics.close();journal.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='auto');p.add_argument('--resume',action='store_true');a=p.parse_args()
    train(json.loads(a.config.read_text()),a.output,json.loads(a.catalog.read_text()),a.device,a.resume)

if __name__=='__main__':main()
