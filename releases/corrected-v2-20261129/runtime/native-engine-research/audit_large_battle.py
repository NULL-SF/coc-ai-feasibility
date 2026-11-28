"""Audit complete visual/headless TH11 traces against each other and APK data."""
import collections
import gzip
import hashlib
import json
from engine_runtime import ROOT
from original_data_catalog import record, level_value


def main():
    folder = ROOT / 'android-runtime/th11-visual-loaded-defenses'
    visual = json.load(gzip.open(folder / 'trace.json.gz', 'rt'))
    full_reference = ROOT / 'android-runtime/th11-loaded-headless-full.json.gz'
    headless = json.load(gzip.open(full_reference, 'rt')) if full_reference.exists() else json.loads((ROOT / 'android-runtime/th11-loaded-headless.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    frames = visual['frames']
    checksums = [f['native_checksum'] for f in frames]
    differences = [i for i, (a, b) in enumerate(zip(checksums, headless['checksums'])) if a != b]
    snapshots = {f['step']: f for f in frames}
    state_differences = [f['step'] for f in headless['frames'] if snapshots.get(f['step']) != f]
    buildings = {x['id']: x for x in visual['scenario']['layout']['buildings']}
    hp_checks = []
    hero_hp_checks = []
    for entity in frames[0]['entities']:
        if entity['id'] in buildings and 'max_hp_raw' in entity:
            b = buildings[entity['id']]
            expected = int(level_value(record('buildings', b['data']), b['lvl'], 'Hitpoints', '0')) * 100
            hp_checks.append({'id': entity['id'], 'name': entity['name'], 'expected': expected,
                              'actual': entity['max_hp_raw'], 'passed': expected == entity['max_hp_raw']})
        if entity['data'] // 1000000 == 28:
            levels = {x['id']: x['cnt'] for x in visual['scenario']['defender']['hero_upgrade']}
            expected = int(level_value(record('heroes', entity['data']), levels[entity['data']], 'Hitpoints', '0')) * 100
            hero_hp_checks.append({'name': entity['name'], 'expected': expected, 'actual': entity['max_hp_raw'], 'passed': expected == entity['max_hp_raw']})
    events = summary.get('native_mechanic_events', [])
    castle = [e for e in events if e.get('castle_birth')]
    abilities = [e for e in events if e['event'] == 'hero_ability']
    requested_abilities = {(a['data'], a['step']) for a in visual['scenario']['actions'] if a['kind'] == 'ability'}
    requested_ability_results = [e for e in abilities if (e['data'], e['clock']) in requested_abilities]
    trap_paths = collections.Counter(e['name'] for e in events if e['event'] == 'trap_native_path')
    result = {
        'official_client_reference': False,
        'scope': 'same pinned original library, visual ART component versus fresh headless Android component; not independent official equivalence',
        'same_scenario': visual['scenario'] == headless['scenario'],
        'native_checksum_frames': len(checksums), 'headless_checksum_frames': len(headless['checksums']),
        'all_native_checksums_equal': checksums == headless['checksums'], 'checksum_differences': differences,
        'full_state_snapshots_compared': len(headless['frames']), 'state_differences': state_differences,
        'all_complete_frames_equal': frames == headless['frames'],
        'complete': frames[-1]['ended'] and headless['final']['ended'],
        'final_step': frames[-1]['step'], 'final_destruction': frames[-1]['destruction'],
        'all_commands_accepted': summary['all_commands_accepted'],
        'building_hp_checks': hp_checks, 'all_building_hp_checks_passed': all(x['passed'] for x in hp_checks),
        'defender_hero_hp_checks': hero_hp_checks,
        'castle_births': castle, 'hero_ability_execution': abilities,
        'trap_native_paths': dict(trap_paths),
        'unobserved_trap_types': sorted({record('traps', t['data'])['name'] for t in visual['scenario']['layout']['traps']} - set(trap_paths)),
        'native_events_sha256': hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest(),
    }
    result['passed'] = (result['same_scenario'] and result['all_native_checksums_equal'] and not state_differences
                        and result['complete'] and result['all_commands_accepted'] and result['all_building_hp_checks_passed']
                        and all(x['passed'] for x in hero_hp_checks) and bool(castle) and len(requested_ability_results) == len(requested_abilities)
                        and all(x['succeeded'] for x in requested_ability_results))
    destination = ROOT / 'android-runtime/th11-fidelity-audit.json'
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ('building_hp_checks', 'castle_births')}, ensure_ascii=False, indent=2))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
