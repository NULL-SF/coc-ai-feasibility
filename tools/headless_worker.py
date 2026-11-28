"""JSON-lines process boundary for CPU rollout workers; stdout is protocol only."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from coc_battle import HeadlessBattle

def main():
    with HeadlessBattle() as env:
        for line in sys.stdin:
            try:
                value=json.loads(line);op=value['op']
                if op=='reset':result=env.reset(value['scenario'],attack_options=value.get('attack_options'),army_plan=value.get('army_plan'))
                elif op=='draft_context':
                    if 'scenario' in value:
                        from coc_battle import build_draft_context
                        result=build_draft_context(value['scenario'],value.get('attack_options'),scouting=value.get('scouting'))
                    else:result=env.draft_context(value.get('attack_options'),scouting=value.get('scouting'))
                elif op=='observe':result=env.observe()
                elif op=='advance':
                    result=env.advance(value.get('steps',1),value.get('actions',[]),episode_id=value['episode_id'])
                    # JSON transport is an alternative to direct Python/binary usage.
                    result.pop('packed_frames')
                elif op=='close':break
                else:raise ValueError('Unknown operation')
                response={'ok':True,'result':result}
            except Exception as exc:response={'ok':False,'error':str(exc)}
            print(json.dumps(response,separators=(',',':')),flush=True)
if __name__=='__main__':main()
