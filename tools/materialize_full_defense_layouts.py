"""Write the entire active catalog as checked, persistent full-defense scenarios.

Run from the project root with .venv/bin/python. The downloaded archive remains
the reproducible source/backup; the application reads full-defense/manifest.json.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'native-engine-research'))
import layout_library as lib
from extended_scenario import validate_scenario
from full_configuration import POLICY, prepare
from verify_full_defense_dataset import check_scenario, verify_dataset


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2)+'\n').encode()


def main():
    started = time.monotonic()
    source_entries = lib._raw_entries()
    if not source_entries or {e['townhall'] for e in source_entries.values()} != set(range(1, 19)):
        raise ValueError('Expected source catalog spanning all 18 town halls')
    seed = validate_scenario(prepare({
        'layout': {'exp_ver': 2, 'buildings': [
            {'data': 1000001, 'lvl': 0, 'x': 23, 'y': 23}], 'traps': [], 'heroFlags': []},
        'army': [{'data': 4000000, 'count': 1, 'level': 1}],
    }))
    current_by_th = {th: prepare(seed, th) for th in range(1, 19)}
    staging = Path(tempfile.mkdtemp(prefix='.full-defense-staging-', dir=lib.FULL_DEFENSE.parent))
    (staging/'layouts').mkdir()
    entries, conversions = [], []
    try:
        for index, (ident, source) in enumerate(source_entries.items(), 1):
            source_bytes = source['_path'].read_bytes()
            raw = json.loads(source_bytes)
            imported = lib.import_full_layout(current_by_th[source['townhall']], value=raw)
            scenario = imported['scenario']
            scenario.update(id='full-defense-'+ident, title=source['name'])
            check_scenario(scenario, source['townhall'])
            payload = encoded(scenario)
            (staging/'layouts'/(ident+'.json')).write_bytes(payload)
            layout = scenario['layout']
            entry = {k: v for k, v in source.items() if k != '_path'}
            entry.update(
                buildings=len(layout['buildings']),
                walls=sum(o['data'] == 1000010 for o in layout['buildings']),
                traps=len(layout['traps']), full_defense=True,
                configuration_policy=POLICY, configuration_version='18.647.3',
                sha256=hashlib.sha256(payload).hexdigest(),
                source_path=str(source['_path'].relative_to(lib.REPOSITORY)),
                source_sha256=hashlib.sha256(source_bytes).hexdigest(),
            )
            entries.append(entry)
            conversions.append({'id': ident, 'townhall': source['townhall'],
                                'source': entry['source_path'], 'changes': imported['import_summary']})
            if index % 50 == 0 or index == len(source_entries):
                print(f'Converted and checked {index}/{len(source_entries)}', flush=True)
        manifest = {
            'schema_version': 1, 'configuration_policy': POLICY,
            'apk_version': '18.647.5', 'asset_version': '18.647.3',
            'source_version': lib.VERSION, 'entry_count': len(entries),
            'defense_scope': 'regular main-village stock, max legal levels, full ammo, '
                             'weapons, mini levels, defending hero slots and guardian inventory',
            'reinforcements': 'current user composition is retained when importing a layout',
            'entries': entries,
        }
        (staging/'manifest.json').write_bytes(encoded(manifest))
        report = verify_dataset(staging, roundtrip=True)
        report.update(conversions=conversions, seconds=time.monotonic()-started)
        audit = ROOT/'android-runtime/full-defense-dataset-audit'
        audit.mkdir(exist_ok=True)
        if lib.FULL_DEFENSE.exists():
            # An exact repeat is a no-op. Changed releases keep the previous
            # complete dataset, and never mix old and new layout files.
            old = (lib.FULL_DEFENSE/'manifest.json').read_bytes()
            if old == (staging/'manifest.json').read_bytes():
                verify_dataset(lib.FULL_DEFENSE, roundtrip=False)
                shutil.rmtree(staging)
            else:
                backup = audit/('full-defense-before-'+str(time.time_ns()))
                lib.FULL_DEFENSE.rename(backup)
                try:
                    staging.rename(lib.FULL_DEFENSE)
                except BaseException:
                    backup.rename(lib.FULL_DEFENSE)
                    raise
        else:
            staging.rename(lib.FULL_DEFENSE)
        (audit/'materialization.json').write_bytes(encoded(report))
        print(f'Installed {len(entries)} verified full-defense layouts at {lib.FULL_DEFENSE}', flush=True)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


if __name__ == '__main__':
    main()
