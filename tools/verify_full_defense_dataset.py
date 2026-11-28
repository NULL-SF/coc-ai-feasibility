"""Independently reconcile stored full-defense data against pinned source tables."""
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'native-engine-research'))
from original_data_catalog import catalog, record, level_value
from extended_scenario import validate_scenario
from engine_runtime import OUT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def highest(meta, bound, field='TownHallLevel'):
    return max((i for i in range(len(meta['rows']))
                if int(level_value(meta, i, field, '0')) <= bound), default=-1)


@lru_cache(maxsize=18)
def reference_stock(th):
    # Re-read the actual TH CSV (including inheritance) instead of asking the
    # generator for its expected counts. Independently subtract merge inputs.
    limits = {}
    with (OUT/'decoded-assets/logic/townhall_levels.csv').open() as stream:
        for row in list(csv.DictReader(stream))[1:]:
            limits.update({k: v for k, v in row.items() if v != ''})
            if int(row['Name']) == th:
                break
        else:
            raise ValueError('Missing reference town hall')
    result = {}
    for group in ('buildings', 'traps'):
        counts = Counter()
        for ident, meta in catalog(group).items():
            eligible = level_value(meta, 0, 'VillageType', '0') == '0'
            eligible &= not any(level_value(meta, 0, field, 'FALSE') == 'TRUE'
                                for field in ('Deprecated', 'EnabledByCalendar',
                                              'EnabledBySuperLicence', 'SeasonalDefense'))
            count = 1 if ident == 1000001 else int(limits.get(meta['name'], '0'))
            if eligible and count and (ident == 1000001 or highest(meta, th) >= 0):
                counts[ident] = count
        result[group] = counts
    ship = next(m for m in catalog('village_objects').values() if m['name'] == 'Shipyard')
    if th < int(level_value(ship, 0, 'TownHallLevel')):
        result['buildings'].pop(1000064, None)
    by_name = {m['name']: m for m in catalog('buildings').values()}
    consumed = Counter()
    for ident, count in result['buildings'].items():
        meta = record('buildings', ident)
        lvl = th-1 if ident == 1000001 else highest(meta, th)
        for value in level_value(meta, lvl, 'MergeRequirement').split(';'):
            if value.strip():
                name, minimum, _ = value.split(':')
                require(highest(by_name[name], th)+1 >= int(minimum), 'Merge input locked')
                consumed[by_name[name]['id']] += count
    for ident, count in consumed.items():
        require(result['buildings'][ident] >= count, 'Merge input count underflow')
        result['buildings'][ident] -= count
        if not result['buildings'][ident]:
            del result['buildings'][ident]
    return result


def check_scenario(scenario, th):
    require(1 <= th <= 18, 'Town hall outside pinned version')
    require(scenario.get('configuration_policy') == 'full-attack-defense-v1', 'Missing full configuration policy')
    layout = scenario['layout']
    require(layout.get('exp_ver') == 2, 'Coordinates must use exp_ver=2')
    expected = reference_stock(th)
    cells, ids = set(), set()
    for group in ('buildings', 'traps', 'heroFlags'):
        if group in expected:
            require(Counter(o['data'] for o in layout[group]) == expected[group], f'TH{th}: {group} stock mismatch')
        for obj in layout[group]:
            meta = record('hero_flags' if group == 'heroFlags' else group, obj['data'])
            lvl = 0 if group == 'heroFlags' else th-1 if obj['data'] == 1000001 else highest(meta, th)
            require(type(obj['lvl']) is int and obj['lvl'] == lvl, f'TH{th}: incorrect level for {meta["name"]}')
            require(obj['id'] not in ids, 'Duplicate object ID')
            ids.add(obj['id'])
            x, y = obj['x'], obj['y']
            w, h = (int(level_value(meta, lvl, k, '1')) for k in ('Width', 'Height'))
            require(type(x) is int and type(y) is int and 3 <= x and 3 <= y and x+w <= 47 and y+h <= 47,
                    f'TH{th}: invalid bounds for {meta["name"]}')
            area = {(a, b) for a in range(x, x+w) for b in range(y, y+h)}
            require(not cells & area, f'TH{th}: overlapping footprint for {meta["name"]}')
            cells |= area
            if group != 'buildings':
                continue
            ammo = int(level_value(meta, lvl, 'AmmoCount', '0'))
            if ammo:
                require(obj.get('ammo') == ammo, f'TH{th}: incomplete ammo')
            mini_name = level_value(meta, lvl, 'MiniLevels') if lvl == len(meta['rows'])-1 else ''
            mini = next((m for m in catalog('mini_levels').values() if m['name'] == mini_name), None)
            mini_lvl = highest(mini, th, 'RequiredTownHallLevel') if mini else -1
            require(obj.get('minilvl', -1) == mini_lvl, f'TH{th}: incorrect mini level')
            weapon_name = '' if level_value(meta, lvl, 'HousesGuardians', 'FALSE') == 'TRUE' else level_value(meta, lvl, 'Weapon')
            if weapon_name:
                weapon = next(m for m in catalog('weapons').values() if m['name'] == weapon_name)
                require(obj.get('wp_lvl', 0) == len(weapon['rows'])-1, f'TH{th}: weapon level mismatch')
    hero_hall = next((m for m in catalog('buildings').values() if m['name'] == 'Hero Hall'), None)
    hall_level = highest(hero_hall, th)+1
    slot_meta = next(m for m in catalog('globals').values() if m['name'] == 'TAVERN_LEVEL_TO_HERO_SLOT_COUNT')
    slots = max((int(r['AltNumberArray']) for r in slot_meta['rows']
                 if r.get('NumberArray') and int(r['NumberArray']) <= hall_level), default=0)
    hero_levels = {m['id']: min(highest(m, th, 'RequiredTownHallLevel'),
                              highest(m, hall_level, 'RequiredHeroTavernLevel'))
                   for m in catalog('heroes').values()
                   if level_value(m, 0, 'VillageType', '0') == '0'
                   and level_value(m, 0, 'Deprecated', 'FALSE') != 'TRUE'}
    hero_levels = {ident: lvl for ident, lvl in hero_levels.items() if lvl >= 0}
    require({h['id']: h['cnt'] for h in scenario['defender']['hero_upgrade']} == hero_levels,
            f'TH{th}: defending hero levels mismatch')
    assigned = [o['m_defendingHero_0'] for o in layout['heroFlags']]
    require(len(assigned) == slots and len(set(assigned)) == slots and set(assigned) <= set(hero_levels),
            f'TH{th}: defending hero slots mismatch')
    require(scenario['defender']['town_hall_lvl'] == th-1, 'Defender town hall mismatch')
    hall = record('buildings', 1000001)
    if level_value(hall, th-1, 'HousesGuardians', 'FALSE') == 'TRUE':
        expected_guardians = {m['id']: len(m['rows'])-1 for m in catalog('guardians').values()
                              if level_value(m, 0, 'VillageType', '0') == '0'
                              and level_value(m, 0, 'Deprecated', 'FALSE') != 'TRUE'}
        actual = {g['m_pGuardian']: g['m_pGuardianUpgradeLevel']
                  for g in layout['guardian_manager']['m_pGuardians']}
        require(actual == expected_guardians, 'Guardian levels mismatch')
    validate_scenario(scenario)


def verify_dataset(directory=None, roundtrip=True):
    import layout_library as lib
    directory = Path(directory or lib.FULL_DEFENSE)
    manifest = json.loads((directory/'manifest.json').read_text())
    require(manifest.get('schema_version') == 1 and manifest.get('configuration_policy') == 'full-attack-defense-v1',
            'Unexpected manifest schema or policy')
    require((manifest.get('apk_version'), manifest.get('asset_version'), manifest.get('source_version')) ==
            ('18.647.5', '18.647.3', lib.VERSION), 'Pinned version mismatch')
    entries = manifest['entries']
    source = lib._raw_entries()
    require(manifest['entry_count'] == len(entries) == len(source), 'Catalog count changed')
    require({e['id'] for e in entries} == set(source), 'Missing, duplicated or unexpected catalog IDs')
    require({e['townhall'] for e in entries} == set(range(1, 19)), 'Town hall coverage changed')
    expected_files = {e['id']+'.json' for e in entries}
    require({p.name for p in (directory/'layouts').iterdir()} == expected_files, 'Unexpected or missing layout files')
    counts, results = Counter(), []
    originals, normalized = set(), set()
    for index, entry in enumerate(entries, 1):
        payload = (directory/'layouts'/(entry['id']+'.json')).read_bytes()
        require(hashlib.sha256(payload).hexdigest() == entry['sha256'], 'Stored layout checksum mismatch')
        source_bytes = source[entry['id']]['_path'].read_bytes()
        require(hashlib.sha256(source_bytes).hexdigest() == entry['source_sha256'], 'Source archive changed')
        require(entry.get('full_defense') is True, 'Missing full-defense catalog marker')
        require(all(entry[k] == source[entry['id']][k]
                    for k in ('name', 'filename', 'townhall', 'kind', 'version')), 'Source identity metadata changed')
        require(entry['source_path'] == str(source[entry['id']]['_path'].relative_to(lib.REPOSITORY)),
                'Source path metadata changed')
        scenario = json.loads(payload)
        th = entry['townhall']
        check_scenario(scenario, th)
        layout = scenario['layout']
        require((entry['buildings'], entry['walls'], entry['traps']) == (
            len(layout['buildings']), sum(o['data'] == 1000010 for o in layout['buildings']), len(layout['traps'])),
            'Catalog stock metadata mismatch')
        originals.add((th, lib.placement_key(json.loads(source_bytes))))
        normalized.add((th, lib.placement_key(layout)))
        if roundtrip:
            value = lib.import_layout(scenario, value=layout)
            summary = value['import_summary']
            require(not any(summary[k] for k in ('added', 'moved', 'omitted', 'levels_updated', 'modes_adjusted')),
                    'Stored full-defense layout still requires import repairs')
            require(value['scenario']['layout'] == layout, 'Stored layout changes after reimport')
            require(scenario == validate_scenario(deepcopy(scenario)), 'Scenario validation changes stored data')
        counts[th] += 1
        results.append({'id': entry['id'], 'townhall': th, 'passed': True})
        if index % 100 == 0 or index == len(entries):
            print(f'Verified stored layouts {index}/{len(entries)}', flush=True)
    return {'passed': True, 'entries': len(entries), 'by_townhall': dict(sorted(counts.items())),
            'roundtrip_checked': roundtrip, 'source_placements': len(originals),
            'normalized_placements': len(normalized),
            'checks': ['source and output SHA256', 'catalog identity and coverage',
                       'stock reconciled independently to pinned CSV and merge ingredients',
                       'maximum levels, ammo, mini levels and weapons',
                       'defending heroes and guardians', 'unique object IDs and bounded nonoverlapping footprints',
                       'policy validation', 'exact layout reimport without repairs' if roundtrip else 'roundtrip skipped'],
            'results': results}


def verify_rejections(directory=None):
    import layout_library as lib
    from unittest.mock import patch
    directory = Path(directory or lib.FULL_DEFENSE)
    manifest = json.loads((directory/'manifest.json').read_text())
    entry = next(e for e in manifest['entries'] if e['filename'] == 'townhall18.json')
    path = directory/'layouts'/(entry['id']+'.json')
    scenario = json.loads(path.read_bytes())
    bad = []
    value = deepcopy(scenario); value['layout']['traps'].pop()
    bad.append(('missing trap', value))
    value = deepcopy(scenario)
    next(o for o in value['layout']['buildings'] if o['data'] == 1000010)['lvl'] -= 1
    bad.append(('underlevel wall', value))
    value = deepcopy(scenario)
    next(o for o in value['layout']['buildings'] if o.get('ammo', 0))['ammo'] = 0
    bad.append(('empty ammunition', value))
    value = deepcopy(scenario); value['layout']['buildings'][0]['x'] = 47
    bad.append(('out of bounds', value))
    value = deepcopy(scenario); a, b = value['layout']['buildings'][:2]
    b.update(x=a['x'], y=a['y'])
    bad.append(('overlapping buildings', value))
    value = deepcopy(scenario); value['defender']['hero_upgrade'][0]['cnt'] -= 1
    bad.append(('underlevel defending hero', value))
    value = deepcopy(scenario)
    value['layout']['guardian_manager']['m_pGuardians'][0]['m_pGuardianUpgradeLevel'] -= 1
    bad.append(('underlevel guardian', value))
    checked = []
    for label, value in bad:
        try:
            check_scenario(value, 18)
        except ValueError:
            checked.append(label)
        else:
            raise ValueError('Validator accepted '+label)
    forged = dict(entry, _path=path, sha256='0'*64)
    with patch.object(lib, '_entries', return_value={entry['id']: forged}):
        try:
            lib.read_entry(entry['id'])
        except ValueError as exc:
            require('校验失败' in str(exc), 'Unexpected checksum rejection')
            checked.append('tampered file checksum rejected by library reader')
        else:
            raise ValueError('Library reader accepted mismatched checksum')
    return checked


if __name__ == '__main__':
    report = verify_dataset()
    report['rejection_checks'] = verify_rejections()
    destination = ROOT/'android-runtime/full-defense-dataset-audit/verification.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(f'PASS: {report["entries"]} stored full-defense layouts', flush=True)
