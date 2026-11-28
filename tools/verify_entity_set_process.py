"""Verify the new policy against original battles; never starts a training run."""
import argparse,json,time
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.entity_set_policy import EntitySetPolicy
from training.spatial_draft import sample_plan
from training.process_rollout import ProcessRollouts
from training.group_relative import group_advantages
from training.multigpu_grpo import MultiGPUGroupLearner


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--episodes',type=int,default=2)
    p.add_argument('--four-gpu',action='store_true');args=p.parse_args()
    if args.episodes<1:raise ValueError('Need at least one episode')
    torch.set_num_threads(1);torch.manual_seed(122)
    source=json.loads(Path('visualization/ai-replays/hybrid240-train-7de39e42c60c2680139d1a34.json').read_text())
    s,profile=source['scenario'],source['profile']
    s.update(policy_input_encoding='typed-entities-v1',policy_entity_set_draft=True,
             policy_entity_set_current=True,policy_native_positions=True,
             policy_position_subdivisions=2,policy_wait_ticks=[8,240,2048])
    model=EntitySetPolicy(native_positions=True,layers=1).to(args.device)
    start=time.monotonic();drafted=[sample_plan(model.draft,s,profile) for _ in range(args.episodes)]
    print(json.dumps({'stage':'draft','decisions':[len(d) for _,d in drafted],
                      'elapsed':time.monotonic()-start}),flush=True)
    samples=[]
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True) as env:
        with ProcessRollouts(model.combat,env,workers=1,max_batch=8,packed_observations=True) as pool:
            for plan,draft in drafted:
                e,combat=pool.submit(s,profile,plan,version=0,layout_id='native-preflight',label='preflight').result(timeout=900)
                samples.append((e,draft,combat))
                print(json.dumps({'stage':'sampled','number':len(samples),'decisions':len(combat),
                                  'outcome':e['outcome'],'rejected':e['rejected_commands'],
                                  'seconds':e['wall_seconds']},ensure_ascii=False),flush=True)
            sampler=pool.stats()
    assert all(e['outcome']['ended'] and not e['rejected_commands'] and combat and draft
               for e,draft,combat in samples)
    errors=[]
    with torch.no_grad():
        for e,draft,combat in samples:
            for head,steps in ((model.draft,draft),(model.combat,combat)):
                for step in (steps[0],steps[len(steps)//2],steps[-1]):
                    lp,_,_=head.evaluate_batch([step['observation']],[step['action']])
                    errors.append(abs(float(lp[0])-step['log_prob']))
    report=dict(stage='completed',episodes=[dict(draft_decisions=len(d),combat_decisions=len(c),
                stars=e['stars'],damage=e['damage'],score=e['score'],rejected=e['rejected_commands'],
                wall_seconds=e['wall_seconds'],timings=e['timings'],plan=e['plan']) for e,d,c in samples],
                replay_max_abs_error=max(errors),sampler=sampler,elapsed=time.monotonic()-start,
                scope='model-sampled native episodes; optional four-GPU optimizer preflight; no formal training')
    assert report['replay_max_abs_error']<1e-4
    if len(samples)>1:
        advantages,diag=group_advantages([e['score'] for e,_,_ in samples])
        report['group_advantages']=advantages;report['group_diagnostic']=diag
    if args.four_gpu:
        if args.device!='cuda:0':raise ValueError('Four-card preflight expects primary cuda:0')
        learner=MultiGPUGroupLearner(model,devices=['cuda:0','cuda:2','cuda:3','cuda:4'],include_draft=True,
            advantage_method='grpo',epochs=1,minibatch_episodes=4,entropy=0.)
        entries=[]
        for i in range(4):
            e,draft,combat=samples[i%len(samples)]
            # Keep diverse real decisions; fixed positive advantages exercise
            # gradients even if two terminal scores happen to be identical.
            decisions=[combat[0],next((step for step in combat if 'offset_x' in step['action']),combat[0])]
            entries.append(dict(version=0,group_advantage=1.,draft=draft[:3],combat=decisions))
        stats=learner.update(entries)
        assert stats['initial_replay_max_abs_log_ratio']<1e-4
        assert stats['parameter_deltas']['draft']>0 and stats['parameter_deltas']['combat']>0
        checkpoint=args.output.with_suffix('.pt');checkpoint.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(model=model.state_dict(),optimizer=learner.optimizer.state_dict(),version=learner.version),checkpoint)
        restored=EntitySetPolicy(native_positions=True,layers=1).to(args.device)
        reload_learner=MultiGPUGroupLearner(restored,devices=['cuda:0','cuda:2','cuda:3','cuda:4'],include_draft=True,
            advantage_method='grpo',epochs=1,minibatch_episodes=4,entropy=0.)
        saved=torch.load(checkpoint,map_location=args.device,weights_only=False)
        restored.load_state_dict(saved['model']);reload_learner.optimizer.load_state_dict(saved['optimizer'])
        assert saved['version']==learner.version and len(reload_learner.optimizer.state)==len(learner.optimizer.state)
        with torch.no_grad():
            before=model.draft.evaluate_batch([samples[0][1][0]['observation']],[samples[0][1][0]['action']])[0]
            after=restored.draft.evaluate_batch([samples[0][1][0]['observation']],[samples[0][1][0]['action']])[0]
            torch.testing.assert_close(before,after,atol=1e-6,rtol=1e-6)
        report['four_gpu_preflight']=dict(devices=stats['devices'],transitions=stats['transitions'],
            replay_max_abs_error=stats['initial_replay_max_abs_log_ratio'],
            parameter_deltas=stats['parameter_deltas'],checkpoint_reload=True,
            scope='four real-trajectory shards; duplicated as needed, fixed positive advantages')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
