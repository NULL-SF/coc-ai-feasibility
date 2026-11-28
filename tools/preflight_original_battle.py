"""Run an unchanged original CPU scenario and report real command outcomes.

This establishes scenario expectations, not cross-backend numeric parity.
Host wait actions advance time without adding a native command.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenario',type=Path,required=True)
    parser.add_argument('--actions',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    scenario=json.loads(args.scenario.read_text())
    actions=json.loads(args.actions.read_text()) if args.actions else scenario.get('actions',[])
    report=dict(passed=False,scenario=str(args.scenario),actions=str(args.actions) if args.actions else None,
                scope='Original CPU scenario preflight; exact-initial-state GPU lockstep is separate')
    commands=[]
    try:
        with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service) as env:
            env.reset(scenario);print('initialized',flush=True)
            while not env.frame['ended'] and env.frame['step']<16000:
                start=env.frame['step'];ticks=min(240,16000-start);batch=[]
                for item in actions:
                    tick=item.get('tick',item.get('step'))
                    if start<=tick<start+ticks and item['kind']!='wait':
                        batch.append(dict({key:item[key] for key in ('kind','data','x','y','source','slot') if key in item},offset=tick-start))
                commands.extend(env.advance(ticks,batch,endpoint_only=True)['commands'])
            if not env.frame['ended']:raise RuntimeError('Original battle did not terminate within 16000 ticks')
            counts={}
            for command in commands:
                row=counts.setdefault(command['kind'],dict(accepted=0,rejected=0))
                row['accepted' if command['result']==0 else 'rejected']+=1
            report.update(passed=True,ticks=env.frame['step'],outcome=env.battle_outcome(),commands=commands,
                          command_results_by_kind=counts,host_wait_actions=sum(item['kind']=='wait' for item in actions),
                          policy_observer=False)
    except Exception as exc:
        report['error']=repr(exc);raise
    finally:
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps({key:value for key,value in report.items() if key!='commands'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
