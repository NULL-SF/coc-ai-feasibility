"""Compare every decision endpoint against the lossless per-tick native path."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from probe_first_battle import SCENARIO


def main():
    s=json.loads((ROOT/'native-engine-research/international-18.647.5/matrix/manifest.json').read_text())['cases'][0]
    s['layout']=SCENARIO;s['attacker']={'town_hall_lvl':2}
    runs=[]
    with HeadlessBattle(policy_observer=True,reuse_runtime=True, backend='android') as env:
        for endpoint in (False,True):
            env.reset(s);frames=[];commands=[];start=time.monotonic()
            while not env.frame['ended']:
                step=env.frame['step'];actions=[dict(a,offset=a['step']-step) for a in s['actions'] if step<=a['step']<step+8]
                batch=env.advance(8,actions,endpoint_only=endpoint)
                frames.append(env.frame);commands.extend({k:v for k,v in c.items() if k!='pointer'} for c in batch['commands'])
            outcome=env.stepper.exports_sync.battle_outcome(hex(env.env.level),hex(env.env.mode))
            runs.append(dict(frames=frames,commands=commands,outcome=outcome,seconds=time.monotonic()-start))
    assert runs[0]['frames']==runs[1]['frames'],'Decision snapshots changed'
    assert runs[0]['commands']==runs[1]['commands'],'Commands changed'
    assert runs[0]['outcome']==runs[1]['outcome'],'Terminal result changed'
    report=dict(passed=True,identical_decision_endpoints=len(runs[0]['frames']),identical_commands=len(runs[0]['commands']),
                native_ticks=runs[0]['frames'][-1]['step'],outcome=runs[0]['outcome'],
                full_transport_seconds=runs[0]['seconds'],endpoint_transport_seconds=runs[1]['seconds'])
    (ROOT/'android-runtime/spatial-audit/endpoint-sampling.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
