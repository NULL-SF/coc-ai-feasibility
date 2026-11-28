"""Exercise real timeout boundaries in display-compatible and training CPU engines."""
import copy,json,time
from pathlib import Path
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_rollout import episode,terminal_score
from training.learner import advantages

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/timeout-termination-audit-20261121'


def check_boundary(env,scenario,*,late_deployment=False):
    env.reset(copy.deepcopy(scenario));samples=[];late=False;last_before=None;late_commands=[]
    while not env.frame['ended']:
        start=env.frame['step'];outcome=env.battle_outcome()
        if start>=16000:raise RuntimeError('No native termination before safety budget')
        if not samples or start-samples[-1]['step']>=1000 or outcome['remaining_native']<=1:
            samples.append(dict(step=start,**outcome))
        actions=[]
        if late_deployment and not late and start>1800 and outcome['remaining_native']==1:
            command=dict(kind='troop',data=4000059,x=3.572265625,y=31.21875)
            actions=[dict(command,offset=0),dict(command,offset=239)]
            late=True;late_step=start
        count=240 if actions or outcome['remaining_native']>4 else 1
        last_before=dict(step=start,**outcome)
        batch=env.advance(count,actions,endpoint_only=True)
        if actions:late_commands.extend(batch['commands'])
    final=dict(step=env.frame['step'],**env.battle_outcome())
    assert final['ended'] and final['remaining_native']==0,final
    assert final['destruction']<100,final
    final_step=env.frame['step'];rejected=False
    try:env.advance(1,[],endpoint_only=True)
    except ValueError as exc:
        assert 'ended' in str(exc).lower();rejected=True
    assert rejected and env.frame['step']==final_step
    result=dict(backend=env.backend,late_deployment=late_deployment,last_before=last_before,final=final,
                post_terminal_advance_rejected=rejected,action_candidates_after_end=env.action_candidates(),samples=samples)
    assert result['action_candidates_after_end']==[]
    if late_deployment:
        alive=[e for e in env.policy_state()['entities'] if e.get('team')==0 and e['data']==4000059 and e.get('hp_raw',0)>0]
        assert late and len(late_commands)==1 and late_commands[0]['result']==0,late_commands
        assert alive, 'Late deployed troop should still be alive when the timer expires'
        assert final_step<late_step+240
        result.update(late_deployment_step=late_step,executed_commands=late_commands,
                      living_attacker_count_at_timeout=len(alive),post_timeout_scheduled_command_not_executed=True)
    return result


class WaitActor:
    def act(self,observation,hidden=None,**kwargs):
        return dict(resource=0,count_index=0),0.,0.,None


def main():
    OUT.mkdir(exist_ok=True)
    replay=json.loads((ROOT/'visualization/ai-replays/hybrid240-train-7de39e42c60c2680139d1a34.json').read_text())
    scenario=copy.deepcopy(replay['scenario']);scenario['actions']=[];scenario['max_steps']=16000
    report=dict(passed=False,cases=[])
    def save(): (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    began=time.monotonic()
    with HostBionicService() as service, HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        for late in (False,True):
            result=check_boundary(env,scenario,late_deployment=late);report['cases'].append(result);save();print('BOUNDARY',json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)
        result,steps=episode(env,scenario,replay['profile'],replay['plan'],WaitActor(),version=0,layout_id=replay['layout_id'],label='timeout-audit',reward_mode='terminal')
        assert result['outcome']['ended'] and result['remaining']==0
        assert steps[-1]['terminated'] and not any(s['terminated'] for s in steps[:-1])
        assert sum(s['ticks'] for s in steps)==result['ticks']
        assert result['reward_sum']==terminal_score(result['outcome'])
        _,returns=advantages(steps,bootstrap=1000000.)
        assert abs(returns[-1]-steps[-1]['reward'])<1e-8
        train=dict(backend=env.backend,ticks=result['ticks'],remaining=result['remaining'],outcome=result['outcome'],decisions=len(steps),last_terminated=steps[-1]['terminated'],reward=result['score'],reward_sum=result['reward_sum'],terminal_bootstrap_ignored=True)
        report['training_rollout']=train;save();print('TRAINING',json.dumps(train),flush=True)
    with HeadlessBattle(backend='android',policy_observer=True) as env:
        result=check_boundary(env,scenario);report['cases'].append(result);save();print('ANDROID',json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)
    report.update(passed=True,elapsed_seconds=time.monotonic()-began)
    save();print('PASSED',OUT/'report.json',flush=True)

if __name__=='__main__':main()
