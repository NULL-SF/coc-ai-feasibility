"""Special controls must follow real native lifecycle feedback through the actor adapter."""
import json
from copy import deepcopy
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from tools.verify_unified_native import perform,choose
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from original_data_catalog import record
from tools.host_bionic_service import HostBionicService

def main():
    out = ROOT / 'runs/unified-tick-v2-20261122'
    s, _ = make_task()
    p = permanent_attack_profile(18)
    rows = []

    def save(name, **values):
        rows.append(dict(name=name, passed=True, **values))
        (out / 'lifecycle-progress.json').write_text(json.dumps(rows, indent=2) + '\n')
        print(name, 'passed', flush=True)
    with HostBionicService() as service, HeadlessBattle(backend='host-bionic', host_service=service, policy_observer=True, reuse_runtime=True) as env:
        prince = 28000006
        plan = dict(army=[dict(type_id=4000000, count=6)], heroes=[dict(type_id=prince, count=1)], equipment=[dict(hero_type_id=prince, item_type_ids=[90000061, 90000042])])
        b = UnifiedBattle(env, s, p, plan)
        o = b.observation()
        perform(b, [('deploy_troop', dict(resource=4000000, quantity=4)), ('deploy_hero', dict(resource=prince))], wait=16)
        o = b.observation()
        before_ability=o['context']['clock']
        b.apply(o,choose(o,'activate_hero_ability',resource=prince))
        for group_delay in range(120):
            o=b.observation()
            if any(x['choices'][0]['value']=='redeploy_recalled' for x in o['legal_actions']):break
            perform(b,[],wait=1)
        else:raise AssertionError('Portal produced no recalled hand group')
        group_clock=o['context']['clock']
        assert group_clock==before_ability+1+group_delay
        groups = env.policy_state()['recalled_groups']
        chosen_ids={u['id'] for u in groups[0]['units']}
        o=b.observation();r=b.apply(o,choose(o,'redeploy_recalled'))
        after_dispatch=env.policy_state()['recalled_groups']
        assert not any(chosen_ids.intersection(u['id'] for u in g['units']) for g in after_dispatch)
        perform(b,[],wait=1)
        # Further original portal effects may create additional groups on the next tick.
        save('portal_equipment_recall_redeploy', groups=groups, result=r,first_group_after_ticks=group_delay,groups_after_next_tick=env.policy_state()['recalled_groups'])
        ss = deepcopy(s)
        ss['layout']['buildings'][0]['lvl'] = 17
        ss['defender']['town_hall_lvl'] = 17
        ss['layout']['buildings'][1]['lvl'] = len(record('buildings', 1000008)['rows']) - 1
        pp = deepcopy(p)
        for h in pp['heroes']:
            if h['type_id'] == 28000001:
                h['level'] = 1
        plan = dict(army=[dict(type_id=4000000, count=1)], heroes=[dict(type_id=28000001, count=1)], spells=[dict(type_id=26000098, count=2)])
        b = UnifiedBattle(env, ss, pp, plan)
        o = b.observation()
        import numpy as np
        mask = next((x['position_mask'] for x in o['legal_actions'] if x['choices'][0]['value'] == 'deploy_hero'))
        yy, xx = np.nonzero(mask)
        i = np.argmin((xx / 2 - 31) ** 2 + (yy / 2 - 25) ** 2)
        xy = (float(xx[i]) / 2, float(yy[i]) / 2)
        perform(b, [('deploy_hero', dict(resource=28000001, position=xy))], wait=1)
        deaths = []
        revives = []
        for cycle in range(2):
            for _ in range(40):
                state = env.policy_state()
                hero = next((u for u in state['entities'] if u['data'] == 28000001 and u.get('team') == 0), None)
                if hero is not None and hero.get('hp_raw', 0) <= 0:
                    break
                o = b.observation()
                perform(b, [], wait=30)
            else:
                raise AssertionError('Queen did not fall from native damage')
            deaths.append(hero)
            o = b.observation()
            assert not any((x['choices'][0]['value'] == 'deploy_hero' for x in o['legal_actions']))
            pos = (hero['x_raw'] / 512, hero['y_raw'] / 512)
            perform(b, [('cast_spell', dict(resource=26000098, position=pos))], wait=1)
            for delay in range(120):
                candidates = [u for u in env.policy_state()['entities'] if u['data'] == 28000001 and u.get('team') == 0 and (u.get('hp_raw', 0) > 0)]
                if candidates:
                    break
                o = b.observation()
                perform(b, [], wait=1)
            else:
                raise AssertionError('Original Revive produced no living hero')
            assert len(candidates) == 1, candidates
            live = candidates[0]
            revives.append(dict(live, effect_delay_ticks=delay + 1))
        save('same_hero_twice_revived', deaths=deaths, revives=revives)
        b = UnifiedBattle(env, s, p, dict(army=[dict(type_id=4000000, count=1)]))
        total = 0
        while not env.frame['ended'] and total < 15000:
            o = b.observation()
            r = perform(b, [], wait=min(2048, 15000 - total))
            total += r['ticks']
        assert env.frame['ended'], dict(clock=env.frame['step'], outcome=env.battle_outcome())
        save('wait_only_natural_termination', ticks=total, outcome=env.battle_outcome())
    (out / 'lifecycle-report.json').write_text(json.dumps(dict(passed=True, results=rows), indent=2) + '\n')
if __name__ == '__main__':
    main()
