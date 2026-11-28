"""Exercise original donated siege/CC commands and unload in one owned visual component."""
import gzip
import json
from copy import deepcopy
from engine_runtime import ROOT
from original_data_catalog import catalog
from original_special_deployment import queue_raw, inventory, brief


def run(battle, baseline):
    cases = [x for x in catalog('characters').values()
             if x['base'].get('ProductionBuilding') == 'Siege Workshop'
             and x['base'].get('Deprecated') != 'TRUE'
             and x['base'].get('DisableProduction') != 'TRUE']
    report = {'official_client_reference': False,
              'scope': 'Selected level 1 donated sieges and CC release; not all levels, effects, army legality or official client comparison',
              'cases': [], 'error': None}
    try:
        for meta in cases + [None]:
            scenario = deepcopy(baseline)
            scenario['army'] = [{'data': 4000000, 'count': 1, 'level': 1}]
            scenario['actions'] = []
            scenario['attacker'] = {
                'town_hall_lvl': 16, 'alliance_id_low': 1, 'castle_lvl': 10,
                'castle_total': 50, 'castle_used': 5, 'alliance_unit_visit_capacity': 50,
                'castle_total_sm': 1, 'castle_used_sm': int(meta is not None),
                'alliance_unit_siege_visit_capacity': 1,
                'alliance_units': ([{'id': meta['id'], 'cnt': 1, 'lvl': 0}] if meta else [])
                                  + [{'id': 4000000, 'cnt': 5, 'lvl': 0}]}
            battle.create(scenario)
            case = {'data': meta['id'] if meta else 16000000, 'name': meta['name'] if meta else 'Clan Castle',
                    'before': inventory(battle), 'pid': battle.pid}
            report['cases'].append(case)
            queue_raw(battle, 'siege' if meta else 'reinforcement',
                      {'d': case['data'], 'x': 512, 'y': 12288, **({'a': True, 's': 0} if meta else {})})
            battle.advance({'steps': 1})
            case['after_deploy'] = brief(battle)
            battle.advance({'steps': 60})
            if meta:
                queue_raw(battle, 'unload', {'d': meta['id']})
                battle.advance({'steps': 1})
                case['after_unload'] = brief(battle)
            battle.advance({'steps': 240})
            case['final'] = brief(battle)
            case['all_commands_accepted'] = all(c['result'] == 0 for c in battle.commands)
            case['barbarian_entities'] = sum(e['kind'] == 1 and e['data'] == 4000000
                                            for e in battle.observe()['entities'])
            case['deploy_entity_seen'] = any(e['data'] == case['data'] for e in case['after_deploy']['units'])
            case['all_observation_ticks_retained'] = len(battle.frames) == battle.env.step_index + 1
            prefix = ROOT / f"android-runtime/original-special-{case['data']}"
            with gzip.open(str(prefix) + '.json.gz', 'wt') as output:
                json.dump({'frames': battle.frames, 'commands': battle.commands}, output, separators=(',', ':'))
            (prefix.with_suffix('.jpg')).write_bytes(battle.jpeg)
            print('SPECIAL_DEPLOY_CASE', case['name'], case['all_commands_accepted'], case['barbarian_entities'], flush=True)
    except Exception as exc:
        report['error'] = str(exc)
    finally:
        path = ROOT / 'android-runtime/original-special-deployment-battle.json'
        path.write_text(json.dumps(report, indent=2) + '\n')
    return report
