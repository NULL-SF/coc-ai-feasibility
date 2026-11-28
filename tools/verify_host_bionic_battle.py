"""Compare original Android and host-Bionic engines at every decision endpoint."""
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from probe_first_battle import SCENARIO

def run(env,scenario):
    start=time.monotonic();env.reset(scenario);reset_seconds=time.monotonic()-start;frames=[];commands=[];start=time.monotonic()
    while not env.frame['ended']:
        step=env.frame['step'];actions=[dict(a,offset=a['step']-step) for a in scenario['actions'] if step<=a['step']<step+8]
        batch=env.advance(8,actions,endpoint_only=True);frames.append(env.frame)
        commands.extend({k:v for k,v in c.items() if k!='pointer'} for c in batch['commands'])
    outcome=env.stepper.exports_sync.battle_outcome(hex(env.env.level),hex(env.env.mode))
    return dict(frames=frames,commands=commands,outcome=outcome,reset_seconds=reset_seconds,battle_seconds=time.monotonic()-start)

def main():
    scenario=json.loads((ROOT/'native-engine-research/international-18.647.5/matrix/manifest.json').read_text())['cases'][0]
    scenario['layout']=SCENARIO;scenario['attacker']={'town_hall_lvl':2}
    with HeadlessBattle(policy_observer=True,reuse_runtime=True, backend='android') as env:android=run(env,scenario)
    print('Android reference complete',android['outcome'],flush=True)
    with HostBionicService() as service:
        with HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:host=run(env,scenario)
    assert android['commands']==host['commands'],'Command result mismatch'
    assert android['outcome']==host['outcome'],'Terminal result mismatch'
    if android['frames']!=host['frames']:
        for i,(a,b) in enumerate(zip(android['frames'],host['frames'])):
            if a!=b:
                print('first unequal frame',i,'keys',[k for k in a if a[k]!=b[k]],flush=True);break
        raise AssertionError('Decision endpoint/native checksum mismatch')
    result=dict(passed=True,identical_endpoints=len(host['frames']),identical_commands=len(host['commands']),
        native_ticks=host['frames'][-1]['step'],outcome=host['outcome'],android_battle_seconds=android['battle_seconds'],
        host_battle_seconds=host['battle_seconds'],speedup=android['battle_seconds']/host['battle_seconds'],
        original_library_sha256=hashlib.sha256((ROOT/'apk-samples/extracted/international-18.647.5/lib/x86_64/libg.so').read_bytes()).hexdigest(),
        backend='unmodified original APK library; original Bionic; host Linux kernel; private rootless network/mount/user namespaces')
    (ROOT/'runs/layout-exploration-20261116/host-bionic-engine-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
