"""Fresh unified-actor training entry. Example:

python -m training.unified_run --output runs/unified-fresh --catalog .../catalog.json
No legacy checkpoint migration or implicit changes to existing run pointers.
"""
import argparse
from contextlib import ExitStack,contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import random
import os
import time
import traceback
import shutil
import sys
import tempfile
import torch
from .curriculum import make_task
from .layout_tasks import permanent_attack_profile,select_proportional_cases,training_case,task_from_record
from .unified_policy import UnifiedAttackPolicy
from .unified_learner import UnifiedGRPOLearner
from .unified_process_rollout import UnifiedProcessRollouts
from copy import deepcopy
from .spatial_rollout import jsonable

ROOT=Path(__file__).resolve().parents[1]
LINEAR_WAIT_ENCODING='quantity-is-native-ticks-v1'
EXPONENTIAL_WAIT_ENCODING='index 1..9 maps to actual 8*2**(index-1) tick features'


def configure_precision(precision):
    """Configure FP32 without TF32 before models or learner workers are built."""
    if precision not in ('fp32','bf16'):raise ValueError('Unknown compute precision')
    if precision=='fp32':
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    return dict(compute_precision=precision,matmul_precision=torch.get_float32_matmul_precision(),
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32)


def wait_timing(tick_unit):
    if tick_unit==1:
        return dict(tick_unit=1,wait_quantity_encoding=LINEAR_WAIT_ENCODING,
                    wait_schedule=dict(kind='linear',minimum=1,maximum=2048,step=1,unit='native_tick'))
    if tick_unit==8:
        return dict(tick_unit=8,wait_quantity_encoding=EXPONENTIAL_WAIT_ENCODING,
                    wait_schedule=[8*2**i for i in range(9)])
    raise ValueError('Unknown action tick unit')


def apply_timing_transition(run,previous,*,version,optimizer_steps):
    old_timing=wait_timing(previous.get('tick_unit',1))
    if old_timing['tick_unit']==run['tick_unit']:return False
    run['timing_transition']=dict(from_tick_unit=old_timing['tick_unit'],to_tick_unit=run['tick_unit'],
        from_wait_quantity_encoding=previous.get('wait_quantity_encoding',old_timing['wait_quantity_encoding']),
        to_wait_quantity_encoding=run['wait_quantity_encoding'],
        from_wait_schedule=previous.get('wait_schedule',old_timing['wait_schedule']),to_wait_schedule=run['wait_schedule'],
        at_batch=version,optimizer_step=optimizer_steps)
    run.pop('best_selection_key',None);run.pop('best_version',None)
    return True


def update_with_failure_capture(learner,batch,out,*,precision,run_manifest):
    """Keep failed replay inputs verbatim without serializing successful batches."""
    version=learner.version;optimizer_steps=learner.total_optimizer_steps
    try:
        return learner.update(batch)
    except BaseException as exc:
        temporary=None
        try:
            target=Path(out)/f'failed-update-batch-{version}-{time.time_ns()}-{os.getpid()}.pt'
            payload=dict(schema='unified-failed-update-batch-v1',created_at=time.time(),pid=os.getpid(),
                         batch_version=version,version_at_failure=learner.version,
                         optimizer_steps_before=optimizer_steps,optimizer_steps_at_failure=learner.total_optimizer_steps,
                         precision=precision,run_manifest=run_manifest,
                         episode_count=len(batch),decision_count=sum(len(e['steps']) for e in batch),
                         error=repr(exc),traceback=traceback.format_exc(),batch=batch)
            # update may prepare observations in place; preserve those actual replay
            # objects, sampling log probabilities and actions, without JSON conversion.
            with tempfile.NamedTemporaryFile(mode='wb',dir=out,prefix=target.name+'.',suffix='.tmp',delete=False) as stream:
                temporary=Path(stream.name)
                torch.save(payload,stream)
                stream.flush();os.fsync(stream.fileno())
            temporary.replace(target);temporary=None
            print(f'Failed update batch saved to {target}',file=sys.stderr,flush=True)
        except BaseException as capture_error:
            # A full disk or another capture failure must never replace the learner's
            # original exception. Cleanup/reporting are also best effort.
            try:
                if temporary is not None:temporary.unlink(missing_ok=True)
                print(f'Failed to save update batch: {capture_error!r}; original error: {exc!r}',file=sys.stderr,flush=True)
            except BaseException:pass
        raise


def parse_arguments(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True);parser.add_argument('--catalog');parser.add_argument('--device',default='cpu')
    parser.add_argument('--architecture',choices=('legacy','v3','v3-light','v3-parallel','v3-parallel-global3','v3-parallel-entity','v3-parallel-hybrid','v3-parallel-compact','v3-parallel-object','v3-parallel-v2'),default='legacy',help='v3-parallel-global3: spatial grid with three direct fusion layers; v3-parallel-entity: no grid, coordinate-query position head with three direct fusion layers')
    parser.add_argument('--learner-devices',nargs='+');parser.add_argument('--updates',type=int,default=1024)
    parser.add_argument('--learner-microbatches',nargs='+',type=int,help='Initial per-device replay caps, aligned with --learner-devices; OOM may reduce them further')
    parser.add_argument('--learner-execution',choices=('threads','processes'),default='threads')
    parser.add_argument('--precision',choices=('bf16','fp32'),default='fp32')
    parser.add_argument('--fusion-scene-token',action='store_true',help='Separate phase/control scene token from global observed attributes; hybrid entity-only frontends')
    parser.add_argument('--candidate-identity-residual',action='store_true',help='Retain complete candidate object features alongside the fused candidate context; output heads unchanged')
    parser.add_argument('--attribute-record-mlp',action='store_true',help='Shared complete field-record MLP with compact key/value/metadata channels; unified object frontend')
    parser.add_argument('--v2-scene-fusion',action='store_true',help='Three-layer scene fusion without added source embeddings, duplicate xy MLP or final encoder normalization')
    parser.add_argument('--adaptive-candidate-fusion',action='store_true',help='Context-conditioned complete-object residual gain; initial gain one, unchanged output heads')
    parser.add_argument('--owner-detail-gate',action='store_true',help='Shared basic-conditioned gain on complete object details at every depth; unit initial gain')
    parser.add_argument('--relation-object-pooling',action='store_true',help='Preserve complete attribute branches and child relations until object fusion; shared group network')
    parser.add_argument('--status-separated-pooling',action='store_true',help='Keep complete nonknown attribute records in a shared learned residual beside known fields')
    parser.add_argument('--joint-object-fusion',action='store_true',help='Learn shared nonlinear basic/detail interactions in a zero-initialized object residual')
    parser.add_argument('--owner-field-pooling',action='store_true',help='Condition complete member gates on their object before shared pooling')
    parser.add_argument('--spatial-grid-size',type=int,choices=(10,50))
    parser.add_argument('--attribute-encoding',choices=('json','typed'))
    parser.add_argument('--spatial-pooling',choices=('mean','weighted'))
    parser.add_argument('--v2-control-details',action='store_true',help='Add complete control JSON through a small shared scene residual to restoredV2 encoding')
    parser.add_argument('--frontend-sharing',choices=('independent','shared'),help='shared: one recursive encoder for entities, resources, global inputs and action candidates')
    parser.add_argument('--optimizer-steps',type=int)
    parser.add_argument('--ppo-epochs',type=int,default=4);parser.add_argument('--learning-rate',type=float,default=6e-5)
    parser.add_argument('--backbone-learning-rate',type=float,default=2e-5);parser.add_argument('--entropy',type=float,default=.003)
    parser.add_argument('--target-kl',type=lambda v:None if v.lower()=='none' else float(v),default=None)
    parser.add_argument('--groups',type=int,default=4);parser.add_argument('--group-size',type=int,default=8)
    parser.add_argument('--workers',type=int,default=32);parser.add_argument('--inference-devices',nargs='+')
    parser.add_argument('--inference-batch',type=int,default=32);parser.add_argument('--inference-wait',type=float,default=.003)
    parser.add_argument('--tick-unit',type=int,choices=(1,8),default=None,
                        help='Action tick unit; defaults to 1 for v3-parallel, 8 for other architectures')
    parser.add_argument('--replay-window',type=int,default=None)
    parser.add_argument('--replay-batch-limit',type=int,help='Maximum physical replay decisions per GPU call; v3-parallel defaults to 32')
    parser.add_argument('--replay-token-budget',type=int,help='Maximum scene tokens per replay microbatch; v3-parallel defaults to 128000')
    parser.add_argument('--seed',type=int,default=20261122);parser.add_argument('--resume');parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--evaluate-every',type=int,default=32);parser.add_argument('--evaluation-size',type=int,default=64)
    args=parser.parse_args(argv)
    parallel=args.architecture in ('v3-parallel','v3-parallel-global3','v3-parallel-entity','v3-parallel-hybrid','v3-parallel-compact','v3-parallel-object','v3-parallel-v2')
    if args.fusion_scene_token and args.architecture not in ('v3-parallel-hybrid','v3-parallel-compact','v3-parallel-object','v3-parallel-v2'):parser.error('Independent scene token requires a hybrid entity-only architecture')
    if args.v2_control_details and args.architecture!='v3-parallel-v2':parser.error('V2 control details require v3-parallel-v2')
    if args.architecture=='v3-parallel-v2' and not args.fusion_scene_token:parser.error('V2 encoding requires --fusion-scene-token')
    if args.candidate_identity_residual and args.architecture!='v3-parallel-object':parser.error('Candidate identity residual requires v3-parallel-object')
    if args.adaptive_candidate_fusion and not args.candidate_identity_residual:parser.error('Adaptive candidate fusion requires --candidate-identity-residual')
    if args.attribute_record_mlp and args.architecture!='v3-parallel-object':parser.error('Attribute record MLP requires v3-parallel-object')
    if args.owner_detail_gate and args.architecture!='v3-parallel-object':parser.error('Owner detail gate requires v3-parallel-object')
    if args.relation_object_pooling and args.architecture!='v3-parallel-object':parser.error('Relation object pooling requires v3-parallel-object')
    if args.status_separated_pooling and (args.architecture!='v3-parallel-object' or args.attribute_record_mlp or args.owner_detail_gate or args.relation_object_pooling):parser.error('Status separated pooling requires the unchanged shared object-core encoder')
    if args.joint_object_fusion and (args.architecture!='v3-parallel-object' or args.attribute_record_mlp or args.owner_detail_gate or args.relation_object_pooling or args.status_separated_pooling):parser.error('Joint object fusion requires the unchanged shared object-core encoder')
    if args.owner_field_pooling and (args.architecture!='v3-parallel-object' or args.attribute_record_mlp or args.owner_detail_gate or args.relation_object_pooling or args.status_separated_pooling or args.joint_object_fusion):parser.error('Owner field pooling requires the unchanged shared object-core encoder')
    if args.v2_scene_fusion and (args.architecture!='v3-parallel-object' or not args.fusion_scene_token):parser.error('V2 scene fusion requires v3-parallel-object and --fusion-scene-token')
    if args.tick_unit is None:args.tick_unit=1 if parallel else 8
    frontend_defaults=dict(spatial_grid_size=10 if parallel else 50,attribute_encoding='typed' if parallel else 'json',
                           spatial_pooling='weighted' if parallel else 'mean',frontend_sharing='shared' if parallel else 'independent')
    for name,default in frontend_defaults.items():
        value=getattr(args,name)
        if value is None:setattr(args,name,default)
        elif parallel and value!=default:parser.error('v3-parallel requires --'+name.replace('_','-')+' '+str(default))
    if args.replay_window is None:args.replay_window=256 if args.architecture!='legacy' else 64
    if args.replay_window<1:parser.error('Positive replay window required')
    if parallel:
        if args.replay_batch_limit is None:args.replay_batch_limit=32
        if args.replay_token_budget is None:args.replay_token_budget=128000
    if any(value is not None and value<1 for value in (args.replay_batch_limit,args.replay_token_budget)):parser.error('Positive replay batch/token limits required')
    if args.architecture=='legacy' and any(value is not None for value in (args.replay_batch_limit,args.replay_token_budget)):parser.error('Replay batch/token limits require a v3 architecture')
    if args.ppo_epochs<1:parser.error('Positive PPO epochs required')
    if args.optimizer_steps is not None:
        if args.optimizer_steps<1 or args.optimizer_steps%args.ppo_epochs:parser.error('Optimizer budget must be positive and divisible by PPO epochs')
        if args.target_kl is not None:parser.error('Exact optimizer budget requires target-kl none')
        args.updates=args.optimizer_steps//args.ppo_epochs
    if args.workers<1 or args.inference_batch<1 or args.inference_wait<0:parser.error('Invalid worker/batching settings')
    if args.evaluate_every<1 or args.evaluation_size<1 or args.threads<1:parser.error('Positive evaluation/CPU thread settings required')
    if args.groups<1 or args.group_size<2 or args.updates<1:parser.error('Positive groups/updates and group size >=2 required')
    learner_devices=args.learner_devices or [args.device]
    if args.learner_microbatches is not None and (len(args.learner_microbatches)!=len(learner_devices) or any(n<1 for n in args.learner_microbatches)):parser.error('One positive replay cap per learner device required')
    if args.attribute_encoding=='typed' and args.architecture not in ('v3-light','v3-parallel','v3-parallel-global3','v3-parallel-entity','v3-parallel-hybrid','v3-parallel-compact','v3-parallel-object','v3-parallel-v2'):parser.error('Typed attributes require a lightweight v3 architecture')
    if args.frontend_sharing=='shared' and args.architecture not in ('v3-light','v3-parallel','v3-parallel-global3','v3-parallel-entity','v3-parallel-hybrid','v3-parallel-compact','v3-parallel-object','v3-parallel-v2'):parser.error('Shared frontends require a lightweight v3 architecture')
    if args.spatial_pooling=='weighted' and (args.architecture=='legacy' or args.spatial_grid_size!=10):parser.error('Weighted pooling requires v3 with 10x10 fusion regions')
    return args


def build_model(args):
    if args.architecture in ('v3','v3-light','v3-parallel','v3-parallel-global3','v3-parallel-entity','v3-parallel-hybrid','v3-parallel-compact','v3-parallel-object','v3-parallel-v2'):
        from .unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
        policy=UnifiedV3Policy;options={}
        if args.architecture in ('v3-parallel','v3-parallel-global3','v3-parallel-entity','v3-parallel-hybrid','v3-parallel-compact','v3-parallel-object','v3-parallel-v2'):
            from .unified_parallel_policy import UnifiedParallelPolicy
            policy=UnifiedParallelPolicy
            options['wait_quantity_encoding']=wait_timing(args.tick_unit)['wait_quantity_encoding']
        changes=dict(encoder_layers=3,pre_fusion_interaction=False) if args.architecture in ('v3-parallel-global3','v3-parallel-entity','v3-parallel-hybrid','v3-parallel-compact','v3-parallel-object','v3-parallel-v2') else {}
        if args.architecture in ('v3-parallel-entity','v3-parallel-hybrid','v3-parallel-compact','v3-parallel-object','v3-parallel-v2'):changes['spatial_branch']=False
        if args.architecture=='v3-parallel-hybrid':changes['frontend_mode']='hybrid'
        if args.architecture=='v3-parallel-compact':changes['frontend_mode']='hybrid_compact'
        if args.architecture=='v3-parallel-object':changes['frontend_mode']='object_core'
        if args.architecture=='v3-parallel-v2':changes['frontend_mode']='v2'
        changes['fusion_scene_token']=args.fusion_scene_token
        changes['candidate_identity_residual']=args.candidate_identity_residual
        changes['attribute_record_mlp']=args.attribute_record_mlp
        changes['v2_scene_fusion']=args.v2_scene_fusion
        changes['adaptive_candidate_fusion']=args.adaptive_candidate_fusion
        changes['owner_detail_gate']=args.owner_detail_gate
        changes['relation_object_pooling']=args.relation_object_pooling
        changes['status_separated_pooling']=args.status_separated_pooling
        changes['joint_object_fusion']=args.joint_object_fusion
        changes['owner_field_pooling']=args.owner_field_pooling
        changes['v2_control_details']=args.v2_control_details
        config=UnifiedV3Config(recursive_encoder='transformer' if args.architecture=='v3' else 'gated',
            spatial_grid_size=args.spatial_grid_size,attribute_encoding=args.attribute_encoding,
            spatial_pooling=args.spatial_pooling,frontend_sharing=args.frontend_sharing,**changes)
        return policy(config,**options).to(args.device)
    return UnifiedAttackPolicy().to(args.device)


def main():
    args=parse_arguments()
    compute_backend=configure_precision(args.precision)
    learner_devices=args.learner_devices or [args.device]
    out=Path(args.output)
    if out.exists() and any(out.iterdir()) and not args.resume:raise ValueError('Fresh training requires an empty output directory')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(args.threads);random.seed(args.seed);torch.manual_seed(args.seed)
    catalog=json.loads(Path(args.catalog).read_text()) if args.catalog else None
    if catalog:
        tasks=[x for x in catalog['eligible'] if x['split']=='train'];evaluation=select_proportional_cases(catalog,'validation',args.evaluation_size,args.seed)
    else:
        s,_=make_task();tasks=[dict(scenario=s,entry=dict(id='fixture',townhall=18))];evaluation=[]
    if not tasks:raise ValueError('No training layouts')
    model=build_model(args)
    model.compute_precision=args.precision
    # Set runtime limits before replicas are copied or persistent workers capture
    # their reconstruction settings. These do not alter checkpoint parameters.
    if args.replay_batch_limit is not None:model.replay_batch_limit=args.replay_batch_limit
    if args.replay_token_budget is not None:model.replay_token_budget=args.replay_token_budget
    limits=dict(zip(learner_devices,args.learner_microbatches)) if args.learner_microbatches is not None else None
    learner=UnifiedGRPOLearner(model,devices=args.learner_devices,window=args.replay_window,epochs=args.ppo_epochs,learning_rate=args.learning_rate,backbone_learning_rate=args.backbone_learning_rate,entropy=args.entropy,target_kl=args.target_kl,execution=args.learner_execution,microbatch_limits=limits)
    inference_devices=args.inference_devices or [str(model.device)]
    if torch.device(inference_devices[0])!=model.device:raise ValueError('Primary inference device must own the main model')
    available={str(m.device):m for m in learner.replicas}
    inference_models=[model]+[available[d] if d in available else deepcopy(model).to(d) for d in inference_devices[1:]]
    checkpoint=learner.load(args.resume) if args.resume else None
    from extended_scenario import INPUT_PROJECTION_REVISION
    library=ROOT/'apk-samples/extracted/international-18.647.5/lib/x86_64/libg.so'
    source_paths=[p for d in ('training','coc_battle','native-engine-research') for p in (ROOT/d).glob('*.py')]
    source_paths.append(ROOT/'coc_battle/entity_registry_v1.json')
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    run=dict(arguments=vars(args),model=model.checkpoint_manifest(),parameter_counts=model.parameter_counts(),compute_backend=compute_backend,
             engine=dict(version='18.647.5',sha256=hashlib.sha256(library.read_bytes()).hexdigest()),
             catalog_sha256=hashlib.sha256(Path(args.catalog).read_bytes()).hexdigest() if args.catalog else None,input_projection_revision=INPUT_PROJECTION_REVISION,
             **wait_timing(args.tick_unit),preparation_warmup_ticks=8,reward='2*stars+destruction/100',selection='three_star_first_no_time',
             train_layouts=[x['entry']['id'] for x in tasks],validation_layouts=[x['entry']['id'] for x in evaluation],sources=sources)
    run['replay_consistency']=dict(version='distribution-and-outlier-v1',fp32_max_log_error=1e-3,
                                  bf16_max_ratio_roundoff=learner.clip*.25,
                                  bf16_mean_numerical_kl_limit=.5*(learner.clip*.05)**2,
                                  bf16_report_ratio_roundoff_above=learner.clip*.1)
    run['runtime_optimizations']=dict(cyclic_gc='completed-batch-boundaries-v1',
        spatial_metadata='coordinate-layout-cache-v1')
    if args.architecture in ('v3-parallel','v3-parallel-global3','v3-parallel-entity','v3-parallel-hybrid','v3-parallel-compact','v3-parallel-object','v3-parallel-v2'):
        run['numerical_implementation']=dict(recursive_reduction='contiguous-segment-sum',
            shared_recursive_frontend='fp32',terminal_policy_projections='fp32',position_score_matmul='fp32',
            hidden_compute_precision=args.precision,replay_guard_thresholds_changed=False)
    if args.architecture=='v3-parallel-v2':
        run['numerical_implementation']['recursive_reduction']='original-v2-typed-index-add'
    if checkpoint is not None:
        previous=checkpoint.get('run_manifest') or {}
        for key in ('engine','train_layouts','validation_layouts'):
            if previous.get(key)!=run[key]:raise ValueError('Resume changed '+key)
        if previous.get('catalog_sha256') is not None and previous['catalog_sha256']!=run['catalog_sha256']:raise ValueError('Resume changed catalog contents')
        if previous.get('arguments',{}).get('seed')!=args.seed:raise ValueError('Resume changed seed')
        prior_precision=previous.get('arguments',{}).get('precision','fp32')
        if prior_precision!=args.precision:
            run['precision_transition']=dict(from_precision=prior_precision,to_precision=args.precision,
                                             at_batch=learner.version,optimizer_step=learner.total_optimizer_steps)
    if checkpoint is not None:
        for key in ('best_selection_key','best_version'):
            if key in previous:run[key]=previous[key]
    timing_changed=checkpoint is not None and apply_timing_transition(run,previous,
        version=learner.version,optimizer_steps=learner.total_optimizer_steps)
    if checkpoint is not None and previous.get('sources')!=sources and (out/'source').exists():
        shutil.copytree(out/'source',out/'source-history'/('batch-'+str(learner.version)+'-'+str(int(time.time()))))
    if args.catalog and not (out/'catalog.snapshot.json').exists():shutil.copyfile(args.catalog,out/'catalog.snapshot.json')
    (out/'manifest.json').write_text(json.dumps(run,indent=2)+'\n')
    # Persist exact source files, including native command/validation adapters.
    for p in source_paths:
        dest=out/'source'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    def write_json(name,value):
        target=out/name;temp=target.with_suffix(target.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(target)
    def status(state,**extra):
        write_json('status.json',dict(state=state,pid=os.getpid(),updated_at=time.time(),completed_batches=learner.version,
                   batch_budget=args.updates,completed_optimizer_steps=learner.total_optimizer_steps,
                   maximum_optimizer_steps=args.updates*learner.epochs,budget_unit='optimizer_steps' if args.optimizer_steps is not None else 'batches',**extra))
    status('initializing')
    best=tuple(run['best_selection_key']) if run.get('best_selection_key') is not None else None
    @contextmanager
    def failure_guard():
        try:yield
        except BaseException as exc:
            status('interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc))
            write_json('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
            raise
    from .batch_gc import BatchGarbageCollector
    with BatchGarbageCollector() as cyclic_gc,failure_guard(),ExitStack() as stack:
        stack.callback(learner.close)
        pool=stack.enter_context(UnifiedProcessRollouts(model,workers=args.workers,max_batch=args.inference_batch,
                                                       wait_seconds=args.inference_wait,inference_models=inference_models))
        evaluation_pool=None
        def evaluate():
            nonlocal evaluation_pool,best
            status('evaluating')
            learner.synchronize(model,inference_models[1:])
            if evaluation_pool is None:
                evaluation_pool=stack.enter_context(UnifiedProcessRollouts(model,workers=min(args.workers,8),max_batch=args.inference_batch,
                                                                          wait_seconds=args.inference_wait,inference_models=inference_models))
            pending=[]
            for i,t in enumerate(evaluation):
                seed=args.seed+1+i;scenario,_=task_from_record(t,seed);scenario['unified_tick_unit']=args.tick_unit
                pending.append(evaluation_pool.submit_episode(scenario,permanent_attack_profile(t['entry']['townhall']),version=learner.version,
                               layout_id=t['entry']['id'],seed=seed,device_index=i%len(inference_models)))
            results=[{k:e[k] for k in ('layout_id','stars','damage','score')} for e in [evaluation_pool.episode_result(f) for f in pending]]
            key=(sum(r['stars']==3 for r in results),sum(r['stars'] for r in results),sum(r['damage'] for r in results))
            write_json(f'evaluation-{learner.version}.json',results)
            if best is None or key>best:
                best=key;run['best_selection_key']=list(key);run['best_version']=learner.version;learner.save(out/'best.pt',run_manifest=run)
            metrics=dict(version=learner.version,cases=len(results),three_star_rate=key[0]/len(results),mean_stars=key[1]/len(results),mean_damage=key[2]/len(results),best_version=run.get('best_version'))
            write_json('evaluation-latest.json',metrics)
            learner.save(out/'latest.pt',run_manifest=run)
            print(json.dumps(dict(event='evaluation',**metrics)),flush=True)
            pending.clear()
            cyclic_gc.collect()
        if checkpoint is None:
            learner.save(out/'initial.pt',run_manifest=run)
            if evaluation:evaluate()
        elif timing_changed and evaluation:evaluate()
        while learner.version<args.updates:
            status('sampling')
            learner.synchronize(model,inference_models[1:]);futures=[]
            for group in range(args.groups):
                task=training_case(catalog,learner.version*args.groups+group,seed=args.seed) if catalog else tasks[0];p=permanent_attack_profile(task['entry']['townhall'])
                for i in range(args.group_size):
                    seed=args.seed+learner.version*100000+group*args.group_size+i
                    scenario,_=task_from_record(task,seed);scenario['unified_tick_unit']=args.tick_unit
                    futures.append(pool.submit_episode(scenario,p,version=learner.version,layout_id=task['entry']['id'],
                                                       seed=seed,device_index=group%len(inference_models)))
            batch=[pool.episode_result(f) for f in futures]
            diagnostic=learner.normalize_groups(batch,args.group_size)
            with gzip.open(out/f'episodes-{learner.version}.json.gz','wt',compresslevel=1) as stream:
                json.dump(jsonable([{k:v for k,v in e.items() if k!='steps'} for e in batch]),stream)
            status('updating')
            stats=update_with_failure_capture(learner,batch,out,precision=args.precision,run_manifest=run)
            stats.update(mean_score=sum(e['score'] for e in batch)/len(batch),mean_stars=sum(e['stars'] for e in batch)/len(batch),groups=diagnostic,sampling=pool.stats())
            with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(stats)+'\n')
            learner.save(out/'latest.pt',run_manifest=run);print(json.dumps(stats),flush=True)
            if evaluation and (learner.version%args.evaluate_every==0 or learner.version==args.updates):evaluate()
            batch.clear();futures.clear()
            gc_stats=cyclic_gc.collect()
            write_json('runtime-maintenance.json',dict(version=learner.version,cyclic_gc=gc_stats,updated_at=time.time()))
            status('running')
    status('budget_complete')
    write_json('summary.json',dict(state='budget_complete',completed_batches=learner.version,batch_budget=args.updates,
               completed_optimizer_steps=learner.total_optimizer_steps,maximum_optimizer_steps=args.updates*learner.epochs,
               best_version=run.get('best_version'),best_selection_key=best,reward=run['reward'],budget_unit='optimizer_steps' if args.optimizer_steps is not None else 'batches'))


if __name__=='__main__':main()
