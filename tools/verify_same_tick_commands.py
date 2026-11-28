"""Verify original APK command execution, inventory and spawns within one tick."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coc_battle import HeadlessBattle
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.host_bionic_service import HostBionicService

TRACE = r'''
const b=Process.getModuleByName('libg.so').base;
let ticks=0, limits=[];
Interceptor.attach(b.add(0x102eb00),{onEnter(){ticks++;}});
Interceptor.attach(b.add(0xe071c0),{
 onEnter(a){this.item={tick_call:ticks,clock:a[1].toInt32(),cost:a[2].toInt32(),
   parameters:[0,8,16].map(o=>a[0].add(o).readS64().toString())};},
 onLeave(ret){limits.push({...this.item,allowed:(ret.toInt32()&255)!==0});}
});
rpc.exports={reset(){ticks=0;limits=[];},read(){return {tick_calls:ticks,limits};}};
'''


def troop(ident=4000000, x=1, y=24):
    return dict(kind='troop', data=ident, x=x, y=y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'runs/same-tick-commands-20261122/report.json')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scenario, _ = make_task()
    profile = permanent_attack_profile(18)
    base = dict(army=[dict(type_id=4000000, count=12), dict(type_id=4000001, count=8)])
    cases = [
        ('four_same_point_initial', base, [troop() for _ in range(4)], 0),
        ('eight_same_point_initial', base, [troop() for _ in range(8)], 0),
        ('four_same_point_after16', base, [troop() for _ in range(4)], 16),
        ('eight_same_point_after60', base, [troop() for _ in range(8)], 60),
        ('twelve_same_point_after60', base, [troop() for _ in range(12)], 60),
        ('four_split_points', base, [troop(y=20) for _ in range(2)]+[troop(y=28) for _ in range(2)], 60),
        ('mixed_troop_types', base, [troop() for _ in range(4)]+[troop(4000001) for _ in range(3)], 60),
        ('troops_and_spell', dict(base, spells=[dict(type_id=26000000, count=1)]),
         [troop() for _ in range(3)]+[dict(kind='spell', data=26000000, x=24, y=24)], 60),
        ('inventory_limit', dict(army=[dict(type_id=4000000, count=2)]), [troop() for _ in range(3)], 60),
    ]
    rows = []
    with HostBionicService() as service:
        with HeadlessBattle(backend='host-bionic', host_service=service,
                            policy_observer=True, reuse_runtime=True) as env:
            trace = None
            for name, plan, actions, prewarm in cases:
                env.reset(scenario, attack_options=profile, army_plan=plan)
                if trace is None:
                    trace = env.runtime.session.create_script(TRACE)
                    trace.load()
                trace.exports_sync.reset()
                if prewarm:
                    env.advance(prewarm, [], endpoint_only=True)
                before = {r['data']:r['count'] for r in env.frame['inventory']}
                clock_before = env.env.integer(env.env.level+0x60)
                batch = env.advance(1, actions, endpoint_only=True)
                commands = [{k:v for k,v in c.items() if k!='pointer'} for c in batch['commands']]
                assert env.frame['step']==prewarm+1, env.frame['step']
                assert commands and len({c['clock'] for c in commands})==1, commands
                rate = trace.exports_sync.read()
                assert len(rate['limits'])==len(actions), rate
                assert sum(c['allowed'] for c in rate['limits'])==len(commands), (rate,commands)
                interval, window, previous = map(int, rate['limits'][0]['parameters'])
                # Integer arithmetic recovered from the original e071c0 function.
                now = (clock_before+1)*1000000//60
                predicted_budget = max(0, (now-max(now-window, previous))//interval)
                assert len(commands)==min(len(actions),predicted_budget), (commands,predicted_budget)
                after = {r['data']:r['count'] for r in env.frame['inventory']}
                consumed = {ident:before[ident]-after[ident] for ident in before}
                expected = Counter(c['data'] for c in commands if c['result']==0)
                assert all(consumed[ident]==n for ident,n in expected.items()), (consumed,expected)
                units = [r for r in env.policy_state()['entities'] if r.get('team')==0 and r['data'] in (4000000,4000001)]
                spawned = Counter(r['data'] for r in units)
                expected_troops = {ident:n for ident,n in expected.items() if ident in (4000000,4000001)}
                assert dict(spawned)==expected_troops, (spawned,expected_troops)
                # Confirm throttled commands do not merely execute in later ticks.
                later = env.advance(8, [], endpoint_only=True)
                assert not later['commands'], later['commands']
                assert {r['data']:r['count'] for r in env.frame['inventory']}==after
                rows.append(dict(name=name, passed=True, prewarm_ticks=prewarm, clock_before=clock_before,
                                 clock_after=env.env.integer(env.env.level+0x60),
                                 snapshot_step=prewarm+1, queued=len(actions), executed=len(commands),
                                 throttled=len(actions)-len(commands), rate_trace=rate,
                                 predicted_command_budget=predicted_budget,
                                 commands=commands, no_delayed_commands=True,
                                 inventory_consumed=consumed, spawned_troops=dict(spawned),
                                 spawned_units=[dict(r) for r in units]))
                args.output.with_name('progress.json').write_text(json.dumps(rows, indent=2)+'\n')
                print(json.dumps({k:rows[-1][k] for k in ('name','queued','executed','throttled','inventory_consumed','spawned_troops')}), flush=True)
    library = ROOT/'apk-samples/extracted/international-18.647.5/lib/x86_64/libg.so'
    report = dict(passed=True, engine_version='18.647.5', library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                  scope='Original command queue and native rate limiter on host Bionic; sequential commands before one original logic tick, not parallel CPU execution or a claim about official UI touch throughput.',
                  results=rows)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=True, cases=len(rows), output=str(args.output))), flush=True)


if __name__=='__main__':
    main()
