"""Permanent TH18 catalog through unified masks and original command execution.

Special effect behavior evidence is recorded separately; command acceptance is
not presented as verification of every effect lifecycle.
"""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.host_bionic_service import HostBionicService
from tools.verify_unified_native import perform
from full_configuration import equipment_options
from original_data_catalog import record
from offense_options import super_rules

def main():
    out = ROOT / 'runs/unified-tick-v2-20261122'
    out.mkdir(exist_ok=True, parents=True)
    s, _ = make_task()
    p = permanent_attack_profile(18)
    rows = []

    def run(env, name, plan, op, fields, after=None):
        b = UnifiedBattle(env, s, p, plan)
        o = b.observation()
        r = perform(b, [(op, fields)], wait=1)
        if after:
            after(b)
        rows.append(dict(name=name, passed=True, submitted=r['submitted'], commands=r['commands']))
        (out / 'permanent-progress.json').write_text(json.dumps(rows, indent=2) + '\n')
        print(name, 'passed', flush=True)
    queen = 28000001

    def hero_plan(hero, gear=None, pet=None, mode=None):
        d = dict(heroes=[dict(type_id=hero, count=1)], equipment=[dict(hero_type_id=hero, item_type_ids=gear or [])])
        if pet is not None:
            d['pets'] = [dict(hero_type_id=hero, pet_type_id=pet)]
        if mode is not None:
            d['hero_modes'] = [dict(hero_type_id=hero, mode=mode)]
        return d
    with HostBionicService() as service, HeadlessBattle(backend='host-bionic', host_service=service, policy_observer=True, reuse_runtime=True) as env:
        for o in p['army']:
            ident = o['type_id']
            siege = o['siege']
            name = ('siege' if siege else 'super' if ident in super_rules() else 'troop') + ':' + str(ident)
            plan = dict(army=[dict(type_id=ident, count=1)])
            if siege:
                plan['reinforcements'] = [dict(type_id=4000000, count=3)]

            def release(b):
                obs = b.observation()
                if any((x['choices'][0]['value'] == 'unload_siege' for x in obs['legal_actions'])):
                    perform(b, [('unload_siege', dict(resource=ident))])
                else:
                    raise AssertionError('No live siege release')
            run(env, name, plan, 'deploy_siege' if siege else 'deploy_troop', dict(resource=ident), release if siege else None)
        for o in p['spells']:
            ident = o['type_id']
            n = min(2, p['capacities']['spell_housing'] // o['housing'])
            run(env, 'spell:' + str(ident), dict(army=[dict(type_id=4000000, count=1)], spells=[dict(type_id=ident, count=n)]), 'cast_spell', dict(resource=ident, quantity=n, position=(24, 24)))
        for h in p['heroes']:
            ident = h['type_id']
            modes = (0, 1) if ident == 28000002 else (None,)
            for mode in modes:
                run(env, f'hero:{ident}:{mode}', hero_plan(ident, mode=mode), 'deploy_hero', dict(resource=ident))
        for pet in p['pets']:
            run(env, 'pet:' + str(pet['type_id']), hero_plan(queen, pet=pet['type_id']), 'deploy_hero', dict(resource=queen))
            assert any((u['data'] == pet['type_id'] for u in env.policy_state()['entities'])), pet
        for gear in p['equipment']:
            ident = gear['type_id']
            hero = next((h for h in p['heroes'] if any((x['data'] == ident for x in equipment_options(18, dict(data=h['type_id'], level=h['level'], name=record('heroes', h['type_id'])['name']))))))
            opts = [x['data'] for x in equipment_options(18, dict(data=hero['type_id'], level=hero['level'], name=record('heroes', hero['type_id'])['name']))]
            partner = next((x for x in opts if x != ident))

            def activate(b):
                obs = b.observation()
                if any((x['choices'][0]['value'] == 'activate_hero_ability' for x in obs['legal_actions'])):
                    perform(b, [('activate_hero_ability', dict(resource=hero['type_id']))], wait=16)
            run(env, 'equipment:' + str(ident), hero_plan(hero['type_id'], [ident, partner]), 'deploy_hero', dict(resource=hero['type_id']), activate)
        for o in p['reinforcements']:
            ident = o['type_id']
            if o['housing'] > p['capacities']['reinforcement_spell_housing' if ident // 1000000 == 26 else 'reinforcement_housing'] and (not o['siege']):
                continue
            spell = ident // 1000000 == 26
            siege = o['siege']
            run(env, 'donated:' + str(ident), dict(reinforcements=[dict(type_id=ident, count=1)]), 'cast_spell' if spell else 'deploy_siege' if siege else 'deploy_reinforcements', dict(source='donated', resource=ident, position=(24, 24) if spell else (1, 24)) if spell or siege else {})
    report = dict(passed=True, engine_version='18.647.5', cases=len(rows), results=rows, scope='All TH18 permanent choices through unified candidates and real native command execution; pet spawn identities checked. Detailed effect lifecycles have separate reports.')
    (out / 'permanent-report.json').write_text(json.dumps(report, indent=2) + '\n')
if __name__ == '__main__':
    main()
