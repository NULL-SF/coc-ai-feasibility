"""Two real panels on GPUs 0/1/3/4: window/memory balance and constant reuse."""
import argparse
from copy import deepcopy
import json,statistics,time
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.entity_set_policy import EntitySetPolicy
from training.group_relative import group_advantages
from training.layout_tasks import task_from_record,training_case
from training.multigpu_grpo import MultiGPUGroupLearner
from training.process_rollout import ProcessRollouts
from training.spatial_draft import sample_plans


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--catalog',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False);cfg=saved['config'];catalog=json.loads(a.catalog.read_text())
    devices=['cuda:0','cuda:1','cuda:3','cuda:4'];torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    model=EntitySetPolicy(native_positions=cfg['native_positions'],layers=cfg['entity_layers'],query_chunk=cfg['entity_query_chunk']).to(devices[0])
    learner=MultiGPUGroupLearner(model,devices=devices,include_draft=True,advantage_method='grpo',epochs=4,minibatch_episodes=32,
        entropy=cfg['entropy'],learning_rate=cfg['lr'],backbone_learning_rate=cfg['lr']/3)
    report=dict(checkpoint_version=saved['version'],devices=devices,workers=32,group_size=8,batch_size=32,optimizer_steps=4,
        trials=[],panels=[],constant_trials=[],scope='Two real panels, each four villages with eight independent drafts/rollouts; frozen checkpoint and Adam state restored each trial; four 48GB training devices, GPU0 inference, same32 CPUs. Increasing/reversed compute-window sweeps with actual allocated GPU memory. No four-GPU inference trial.')
    windows=(64,128,256,512);failed=set();recordings=[]
    def save():a.output.write_text(json.dumps(report,indent=2)+'\n')
    def sync():
        for d in devices:torch.cuda.synchronize(d)
    def reset():
        model.load_state_dict(saved['model']);learner.optimizer.load_state_dict(deepcopy(saved['optimizer']));learner.version=saved['version']
        for r in learner.replicas:r.zero_grad(set_to_none=True)
    def trial(entries,panel,window,constants=True,warmup=False,kind='trials'):
        reset();learner.feedforward_window=window;learner.optimize_constants=constants
        for d in devices:torch.cuda.synchronize(d);torch.cuda.reset_peak_memory_stats(d)
        began=time.perf_counter()
        try:
            stats=learner.update(entries);sync();dt=time.perf_counter()-began
        except torch.cuda.OutOfMemoryError:
            for r in learner.replicas:r.zero_grad(set_to_none=True)
            for d in devices:
                with torch.cuda.device(d):torch.cuda.empty_cache()
            row=dict(panel=panel,window=window,constants=constants,oom=True,warmup=warmup)
            report[kind].append(row);save();print(json.dumps(row),flush=True);failed.add(window);return None
        weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if v.is_floating_point()}
        if panel not in reference:reference[panel]=weights
        diff=max(float((v-reference[panel][k]).abs().max()) for k,v in weights.items())
        assert diff<3e-5,(panel,window,diff)
        assert stats['optimizer_steps']==4 and stats['initial_replay_max_abs_log_ratio']<1e-4
        assert all(r.backbone._input_cache is None and r.backbone.typed_encoder._training_inputs is None for r in learner.replicas)
        assert learner._loss_input_cache is None
        row=dict(panel=panel,window=window,constants=constants,warmup=warmup,seconds=dt,parameter_max_abs_difference=diff,
            replay_error=stats['initial_replay_max_abs_log_ratio'],optimizer_steps=stats['optimizer_steps'],
            peak_allocated_bytes={d:torch.cuda.max_memory_allocated(d) for d in devices})
        report[kind].append(row);save();print(json.dumps(row),flush=True);return row
    reference={}
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True,max_resident_episodes=96) as env:
        with ProcessRollouts(model.combat,env,workers=32,max_batch=32,wait_seconds=.003,packed_observations=True,packed_trajectories=True) as pool:
            for panel in range(2):
                reset();torch.manual_seed(41000+panel)
                cases=[training_case(catalog,saved['cursor']+panel*4+i,seed=cfg['seed']) for i in range(4)];tasks=[]
                for i,item in enumerate(cases):
                    s,_=task_from_record(item,210000+saved['cursor']+panel*4+i)
                    s.update(policy_entity_set_current=True,policy_entity_set_draft=True,policy_input_encoding='typed-entities-v1',
                        policy_native_positions=cfg['native_positions'],policy_position_subdivisions=cfg['position_subdivisions'],policy_wait_ticks=cfg['wait_ticks'])
                    tasks.extend((deepcopy(s),deepcopy(item['profile'])) for _ in range(8))
                drafted=sample_plans(model.draft,tasks)
                fs=[pool.submit(s,profile,plan,version=learner.version,layout_id=cases[i//8]['entry']['id'],label='48g-window',reward_mode=cfg['reward_mode']) for i,((s,profile),(plan,_)) in enumerate(zip(tasks,drafted))]
                samples=[f.result(timeout=900) for f in fs];entries=[]
                assert all(e['outcome']['ended'] and e['rejected_commands']==0 for e,_ in samples)
                for first in range(0,32,8):
                    adv,_=group_advantages([e['score'] for e,_ in samples[first:first+8]])
                    for i,value in enumerate(adv,first):
                        ds=drafted[i][1]
                        if ds:ds[-1]['reward']=samples[i][0]['score']
                        entries.append(dict(version=saved['version'],draft=ds,combat=samples[i][1],device_group=i//8,group_advantage=value))
                # Retain exact CPU trajectories for reproducible follow-up profiling.
                torch.save(entries,a.output.parent/f'panel-{panel}-trajectories.pt');recordings.append(entries)
                report['panels'].append(dict(panel=panel,layout_ids=[c['entry']['id'] for c in cases],townhalls=[c['entry']['townhall'] for c in cases],
                    draft_states=sum(len(e['draft']) for e in entries),combat_states=sum(len(e['combat']) for e in entries),
                    max_phase_states_per_gpu=max(sum(len(e[phase]) for e in entries if e['device_group']==d) for phase in ('draft','combat') for d in range(4))))
                save()
                trial(entries,panel,64,warmup=True)
                order=windows+tuple(reversed(windows)) if panel==0 else tuple(reversed(windows))+windows
                for window in order:
                    if window not in failed:trial(entries,panel,window)
    summaries=[]
    for w in windows:
        rr=[r for r in report['trials'] if not r['warmup'] and r['window']==w and not r.get('oom')]
        if len(rr)!=4 or w in failed:continue
        summaries.append(dict(window=w,seconds=statistics.mean(r['seconds'] for r in rr),peak_allocated_bytes=max(max(r['peak_allocated_bytes'].values()) for r in rr)))
    report['window_summary']=summaries
    fastest=min(summaries,key=lambda r:r['seconds'])
    # Prefer the smaller window when its mean time is within 5% of the fastest.
    chosen=min((r for r in summaries if r['seconds']<=fastest['seconds']*1.05),key=lambda r:r['window'])
    report['selected_window']=chosen['window'];save()
    for panel,entries in enumerate(recordings):
        for enabled in (False,True,True,False):trial(entries,panel,chosen['window'],constants=enabled,kind='constant_trials')
    report['constant_summary']=[dict(enabled=v,seconds=statistics.mean(r['seconds'] for r in report['constant_trials'] if r['constants']==v)) for v in (False,True)]
    report['limits']='Two panels, four measured repeats per window across the two panels. The smaller compute window is selected within 5% of fastest to avoid extra padding/memory for negligible speed differences. Peak allocated tensor memory excludes unrelated display use and CUDA allocator reserved memory.'
    save();print(json.dumps({'window_summary':summaries,'selected_window':chosen['window'],'constant_summary':report['constant_summary']}),flush=True)

if __name__=='__main__':main()
