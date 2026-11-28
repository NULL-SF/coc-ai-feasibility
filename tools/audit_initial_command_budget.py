"""Trace original command-budget initialization and preparation-time behavior."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.host_bionic_service import HostBionicService

TRACE=r'''
const b=Process.getModuleByName('libg.so').base;
let events=[];
function limiter(p){return [0,8,16].map(o=>p.add(o).readS64().toString());}
Interceptor.attach(b.add(0xe06450),{
 onEnter(a){this.p=a[0];},
 onLeave(){events.push({event:'manager_constructor',limiter:limiter(this.p.add(0x20)),enabled:!!this.p.add(0x38).readU8()});}
});
for(const [name,offset] of [['limiter_constructor',0xe07170],['limiter_configure',0xe071a0]])
 Interceptor.attach(b.add(offset),{
  onEnter(a){this.p=a[0];this.rate=a[1].toInt32();this.burst=a[2].toInt32();},
  onLeave(){events.push({event:name,rate:this.rate,burst:this.burst,limiter:limiter(this.p)});}
 });
Interceptor.attach(b.add(0xe071c0),{
 onEnter(a){this.item={event:'limit_check',clock:a[1].toInt32(),limiter:limiter(a[0])};},
 onLeave(r){events.push({...this.item,allowed:(r.toInt32()&255)!==0});}
});
Interceptor.attach(b.add(0xe11a10),{
 onEnter(a){this.level=a[1];this.t=a[0].add(8).readS32();},
 onLeave(r){events.push({event:'troop_execute',clock:this.level.add(0x60).readS32(),scheduled_clock:this.t,result:r.toInt32()});}
});
rpc.exports={reset(){events=[];},read(){return events;}};
'''


def main():
    out=ROOT/'runs/same-tick-commands-20261122'
    out.mkdir(parents=True,exist_ok=True)
    scenario,_=make_task()
    profile=permanent_attack_profile(18)
    plan=dict(army=[dict(type_id=4000000,count=12)])
    rows=[]
    with HostBionicService() as service:
        with HeadlessBattle(backend='host-bionic',host_service=service,
                            policy_observer=True,reuse_runtime=True) as env:
            env.reset(scenario,attack_options=profile,army_plan=plan)
            original=(ROOT/'native-engine-research/international-18.647.5/libg-init-memory.bin').read_bytes()
            code=[]
            for offset in (0xe06450,0xe07170,0xe071a0,0xe071c0):
                actual=bytes(env.runtime.mem_read(env.runtime.base+offset,96))
                assert actual==original[offset:offset+96],hex(offset)
                code.append(dict(offset=hex(offset),bytes_checked=96,sha256=hashlib.sha256(actual).hexdigest()))
            trace=env.runtime.session.create_script(TRACE)
            trace.load()
            for mode in ('direct','clan_war'):
                for prewarm in (0,8,16,60):
                    trace.exports_sync.reset()
                    env.reset(dict(scenario,battle_mode=mode),attack_options=profile,army_plan=plan)
                    start=env.battle_outcome()
                    manager=env.runtime.read64(env.env.mode+24)
                    def state():
                        return dict(step=env.frame['step'],clock=env.env.integer(env.env.level+0x60),
                                    native_mode=env.env.integer(env.env.level+0x260),
                                    limiter=[int.from_bytes(env.runtime.mem_read(manager+0x20+i,8),'little',signed=True) for i in (0,8,16)],
                                    outcome=env.battle_outcome())
                    initial=state()
                    if prewarm:env.advance(prewarm,[],endpoint_only=True)
                    before=state()
                    env.advance(1,[dict(kind='troop',data=4000000,x=1,y=24) for _ in range(8)],endpoint_only=True)
                    after=state()
                    remaining=next(r['count'] for r in env.frame['inventory'] if r['data']==4000000)
                    events=trace.exports_sync.read()
                    executed=[e for e in events if e['event']=='troop_execute']
                    assert len(executed)==12-remaining
                    assert all(e['result']==0 for e in executed),executed
                    constructors=[e for e in events if e['event']=='manager_constructor']
                    assert constructors and constructors[-1]['limiter']==['14285','142850','0'],constructors
                    row=dict(mode=mode,prewarm=prewarm,initial=initial,before=before,after=after,
                             consumed=12-remaining,events=events)
                    rows.append(row)
                    (out/'initial-budget-progress.json').write_text(json.dumps(rows,indent=2)+'\n')
                    print(json.dumps(dict(mode=mode,prewarm=prewarm,consumed=row['consumed'],
                                          timer_initial=start['remaining_native'],timer_before=before['outcome']['remaining_native'],
                                          timer_after=after['outcome']['remaining_native'])),flush=True)
    report=dict(passed=True,code_matches_original=code,results=rows,
                scope='Pinned original native constructors and direct/clan-war offline entries, not a captured official online-client preparation sequence.')
    (out/'initial-budget-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(rows))),flush=True)


if __name__=='__main__':main()
