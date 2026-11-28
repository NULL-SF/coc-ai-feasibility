"""Verify draft privacy and compilation, optionally with an owned native battle."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coc_battle import (HeadlessBattle, attack_options_from_scenario, build_draft_context,
                       army_plan_from_scenario, compile_army_plan)
from coc_battle.profiles import attack_options_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'android-runtime/draft-pipeline-audit')
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], cwd=ROOT, check=True)
    source = json.loads((ROOT/'android-runtime/input-levels-audit/mixed-scenario.json').read_text())
    before = deepcopy(source)
    profile = attack_options_input(attack_options_from_scenario(source))
    # Native readback must distinguish actual low levels from TH maximums and
    # same-type higher-level own Clan Castle inventory.
    for index, unit in enumerate(profile['army']):
        unit['level'] = index+1
    plan = army_plan_from_scenario(source)
    compiled = compile_army_plan(source, profile, plan)
    public = build_draft_context(source, profile)
    assert compiled['layout'] == source['layout']
    assert compiled['defender'] == source['defender']
    hidden_changed = deepcopy(source)
    hidden_changed['defender']['alliance_units'] = []
    hidden_changed['layout']['traps'] = []
    hidden_changed['layout']['buildings'] = [o for o in hidden_changed['layout']['buildings'] if o['data'] != 1000019]
    assert build_draft_context(hidden_changed, profile) == public
    for name, value in (('attack-options', profile), ('army-plan', plan), ('draft-context', public),
                        ('compiled-scenario', compiled)):
        (output/(name+'.json')).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    report = {'passed': True, 'draft_schema': public['schema_version'],
              'hidden_garrison_traps_and_tesla_invariant': True,
              'original_scenario_unchanged': source == before,
              'defender_and_layout_preserved': True,
              'native': {'performed': False}}
    if args.native:
        from original_layout_scene import serialize_original_avatar
        from coc_battle.dataset import EpisodeWriter, iter_episode_frames
        with HeadlessBattle(backend='android') as env:
            first = env.reset(source, attack_options=profile, army_plan=plan)
            expected = {o['data']: o for group in ('army', 'spells', 'heroes') for o in compiled[group]}
            for unit in first['state']['inventory']:
                assert unit['level'] == expected[unit['data']]['level']
                if unit['data']//1000000 != 28:
                    assert unit['count'] == expected[unit['data']]['count']
            assert env.draft_context() == public
            defender = serialize_original_avatar(env.runtime, env.env.defender)
            rows = lambda avatar: sorted((o['id'], o['lvl'], o['cnt']) for o in avatar.get('alliance_units', []) if o['cnt'])
            assert rows(defender) == rows(source['defender'])
            attacker = serialize_original_avatar(env.runtime, env.env.attacker)
            assert rows(attacker) == rows(compiled['attacker'])
            writer = EpisodeWriter(output/'episodes', env, policy_version='draft-pipeline-verification')
            action = {'kind': 'troop', 'data': compiled['army'][0]['data'], 'x': 1, 'y': 24}
            batch = env.advance(8, [action], episode_id=env.episode_id)
            assert batch['commands'] and all(c['result'] == 0 for c in batch['commands'])
            writer.append(batch, decisions=[{'phase': 'battle', 'action': action, 'ticks': 8}])
            writer.finish(terminated=env.frame['ended'], truncated=not env.frame['ended'],
                          reason='draft-pipeline-verification')
            assert list(iter_episode_frames(writer.path)) == [first['state']]+batch['frames']
            manifest = json.loads((writer.path/'manifest.json').read_text())
            assert manifest['draft']['attack_options']['file'] == 'attack-options.json'
            report['native'] = {'performed': True, 'actual_inventory_levels': first['state']['inventory'],
                'defender_garrison_readback_equal': True, 'attacker_reinforcements_readback_equal': True,
                'public_context_equal': True, 'successful_deployment': True,
                'journal_roundtrip_frames': 1+len(batch['frames']), 'episode_directory': str(writer.path)}
    report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (ROOT/'coc_battle').glob('*.py')}
    (output/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
