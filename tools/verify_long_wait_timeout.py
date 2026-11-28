"""Native one-tick timeout and actual long-WAIT training sample regression."""
import copy,json
from pathlib import Path
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_rollout import advance_policy_interval,episode

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/timeout-termination-audit-20261121'

class LongWaitActor:
    def act(self,obs,hidden=None,**kwargs):
        i=max((i for i,r in enumerate(obs['resources']) if r['kind']=='wait'),key=lambda i:obs['resources'][i]['wait_ticks'])
        return dict(resource=i,count_index=0),0.,0.,None

def main():
    replay=json.loads((ROOT/'visualization/ai-replays/hybrid240-train-7de39e42c60c2680139d1a34.json').read_text())
    scenario=copy.deepcopy(replay['scenario']);scenario.update(actions=[],max_steps=16000,policy_wait_ticks=[8,2048])
    reference=json.loads((OUT/'report.json').read_text());terminal=reference['cases'][0]['final']['step']
    report=dict(passed=False)
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        env.reset(copy.deepcopy(scenario))
        while env.frame['step']<terminal-1:
            env.advance(min(240,terminal-1-env.frame['step']),[],endpoint_only=True)
        assert not env.frame['ended'];before=env.frame['step']
        batch=advance_policy_interval(env,2048,[],None)
        assert env.frame['ended'] and env.frame['step']==before+1 and batch['terminated']
        report['one_tick_remaining']=dict(before=before,requested_wait_ticks=2048,actual_ticks=env.frame['step']-before,final=env.frame['step'],terminated=batch['terminated'])
        print('ONE_TICK',json.dumps(report['one_tick_remaining']),flush=True)
        result,steps=episode(env,scenario,replay['profile'],replay['plan'],LongWaitActor(),version=0,layout_id=replay['layout_id'],label='long-wait-timeout-audit')
        final=result['journal'][-1]
        assert final['selected_wait_ticks']==2048 and 0<final['ticks']<2048
        assert steps[-1]['ticks']==final['ticks'] and steps[-1]['terminated']
        assert sum(s['ticks'] for s in steps)==result['ticks']==terminal
        assert result['outcome']['ended'] and result['remaining']==0
        report['training_long_wait']=dict(requested_wait_ticks=final['selected_wait_ticks'],actual_final_ticks=steps[-1]['ticks'],last_terminated=steps[-1]['terminated'],decisions=len(steps),episode_ticks=result['ticks'],recorded_tick_sum=sum(s['ticks'] for s in steps),reward_sum=result['reward_sum'],outcome=result['outcome'])
        print('TRAINING',json.dumps(report['training_long_wait']),flush=True)
    report['passed']=True;(OUT/'long-wait-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print('PASSED',flush=True)

if __name__=='__main__':main()
