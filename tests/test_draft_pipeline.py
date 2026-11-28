"""Privacy invariance and actual-level compilation; no Android process needed."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from coc_battle import (attack_options_from_scenario, validate_attack_options,
                       build_draft_context, army_plan_from_scenario,
                       validate_army_plan, compile_army_plan)
from coc_battle import sample_defender_reinforcements
from coc_battle.structured_input import build_structured_input

ROOT = Path(__file__).resolve().parents[1]


def scenario():
    return json.loads((ROOT/'android-runtime/input-levels-audit/mixed-scenario.json').read_text())


class DraftPipelineTests(unittest.TestCase):
    def setUp(self):
        self.s = scenario()
        self.profile = attack_options_from_scenario(self.s)
        self.plan = army_plan_from_scenario(self.s)

    def test_unknown_garrison_is_not_empty_garrison(self):
        a = build_draft_context(self.s)
        other = deepcopy(self.s)
        other['defender']['alliance_units'] = []
        self.assertEqual(a, build_draft_context(other))
        self.assertEqual(a['target']['reinforcements']['knowledge'], 'unknown')
        self.assertIsNone(a['target']['reinforcements']['units'])

    def test_hidden_truth_does_not_change_policy_input(self):
        baseline = build_draft_context(self.s)
        changed = deepcopy(self.s)
        changed['id'] = 'private-source-name'
        changed['layout_source'] = {'filename': 'private-hidden-layout'}
        changed['defender']['alliance_units'] = [{'id': 4000008, 'lvl': 0, 'cnt': 2}]
        changed['defender']['castle_used'] = 40
        changed['layout']['traps'] = []
        changed['layout']['buildings'] = [o for o in changed['layout']['buildings'] if o['data'] != 1000019]
        changed['layout']['buildings'].reverse()
        for index, obj in enumerate(changed['layout']['buildings']):
            obj['id'] = 500000000+index
            obj['ammo'] = 123
            obj['private_field'] = 'do-not-copy'
        self.assertEqual(baseline, build_draft_context(changed))
        encoded = json.dumps(baseline)
        for secret in ('private-source-name', 'private-hidden-layout', 'do-not-copy', 'alliance_units', 'layout_source'):
            self.assertNotIn(secret, encoded)

    def test_hidden_buildings_and_traps_are_absent(self):
        target = build_draft_context(self.s)['target']
        self.assertNotIn(1000019, [o['type_id'] for o in target['visible_buildings']])
        self.assertNotIn('traps', target)
        self.assertTrue(all('entity_id' not in o and 'id' not in o for o in target['visible_buildings']))

    def test_visible_building_changes_are_observable(self):
        other = deepcopy(self.s)
        wall = next(o for o in other['layout']['buildings'] if o['data'] == 1000010)
        wall['lvl'] = max(0, wall['lvl']-1)
        self.assertNotEqual(build_draft_context(self.s), build_draft_context(other))

    def test_explicit_scouting_is_separate_from_truth(self):
        known = {'reinforcements': [{'type_id': 4000008, 'count': 1, 'level': None}]}
        context = build_draft_context(self.s, scouting=known)
        self.assertEqual(context['target']['reinforcements']['knowledge'], 'scouted')
        self.assertIsNone(context['target']['reinforcements']['units'][0]['level'])
        empty = build_draft_context(self.s, scouting={'reinforcements': []})
        self.assertEqual(empty['target']['reinforcements']['units'], [])
        self.assertNotEqual(empty, build_draft_context(self.s))
        other = deepcopy(self.s)
        other['defender']['alliance_units'] = []
        self.assertEqual(context, build_draft_context(other, scouting=known))
        with self.assertRaises(ValueError):
            build_draft_context(self.s, scouting={'traps': []})

    def test_options_default_is_only_existing_inventory(self):
        self.assertEqual(self.profile['task'], 'fixed_inventory')
        for group in ('army', 'spells', 'heroes'):
            self.assertEqual({o['type_id'] for o in self.profile[group]}, {o['data'] for o in self.s[group]})
        self.assertEqual(validate_attack_options(self.profile), self.profile)
        other = deepcopy(self.s)
        other['attacker'].pop('town_hall_lvl')
        with self.assertRaises(ValueError):
            attack_options_from_scenario(other)

    def test_compilation_preserves_levels_and_hidden_truth(self):
        before = deepcopy(self.s)
        compiled = compile_army_plan(self.s, self.profile, self.plan)
        self.assertEqual(self.s, before)
        for group in ('army', 'spells', 'heroes', 'layout', 'defender'):
            self.assertEqual(compiled[group], self.s[group], group)
        self.assertEqual(compiled['attacker']['alliance_units'], self.s['attacker']['alliance_units'])
        self.assertEqual(compiled['attacker']['character_item_upgrades'], self.s['attacker']['character_item_upgrades'])
        self.assertEqual(compiled['actions'], [])
        self.assertEqual(compiled['configuration_policy'], 'input-levels-v1')
        compiled['defender']['alliance_units'].clear()
        self.assertEqual(self.s, before)

    def test_model_cannot_set_levels_or_choose_absent_units(self):
        for mutate in (
            lambda p: p['army'][0].update(level=99),
            lambda p: p['army'][0].update(type_id=4000999),
            lambda p: p.update(defender_reinforcements=[]),
        ):
            plan = deepcopy(self.plan)
            mutate(plan)
            with self.assertRaises(ValueError):
                validate_army_plan(plan, self.profile)

    def test_inventory_and_actual_capacity_are_enforced(self):
        plan = deepcopy(self.plan)
        plan['army'][0]['count'] += 1
        with self.assertRaisesRegex(ValueError, 'inventory'):
            validate_army_plan(plan, self.profile)
        profile = deepcopy(self.profile)
        profile['capacities']['army_housing'] -= 1
        with self.assertRaisesRegex(ValueError, 'capacity'):
            validate_army_plan(self.plan, profile)
        plan = deepcopy(self.plan)
        plan['reinforcements'][0]['count'] += 1
        with self.assertRaises(ValueError):
            validate_army_plan(plan, self.profile)

    def test_equipment_requires_ownership_and_compatible_hero(self):
        for items in ([90009999, 90000000], [90000000, 90000000]):
            plan = deepcopy(self.plan)
            plan['equipment'][0]['item_type_ids'] = items
            with self.assertRaises(ValueError):
                validate_army_plan(plan, self.profile)
        plan = deepcopy(self.plan)
        plan['equipment'] = []
        validated = validate_army_plan(plan, self.profile)
        self.assertEqual({r['hero_type_id'] for r in validated['equipment']},
                         {r['type_id'] for r in validated['heroes']})
        self.assertTrue(all(r['item_type_ids'] == [] for r in validated['equipment']))

    def test_unselected_profile_does_not_maximize_levels(self):
        profile = deepcopy(self.profile)
        profile['task'] = 'planner'
        profile['army'] = [{'type_id': 4000000, 'level': 1, 'available_count': None},
                           {'type_id': 4000001, 'level': 2, 'available_count': None}]
        profile['spells'] = []
        profile['heroes'] = []
        profile['equipment'] = []
        profile['reinforcements'] = []
        profile['capacities'] = dict.fromkeys(profile['capacities'], 0)
        profile['capacities']['army_housing'] = 3
        compiled = compile_army_plan(self.s, profile, {'army': [{'type_id': 4000001, 'count': 3}]})
        self.assertEqual(compiled['army'], [{'data': 4000001, 'count': 3, 'level': 2}])
        self.assertEqual(compiled['spells'], [])
        self.assertEqual(compiled['heroes'], [])
        self.assertEqual(compiled['defender'], self.s['defender'])
        with self.assertRaises(ValueError):
            compile_army_plan(self.s, profile, {'army': [{'type_id': 4000001, 'count': 4}]})

    def test_boolean_and_duplicate_inputs_are_rejected(self):
        profile = deepcopy(self.profile)
        profile['army'][0]['level'] = True
        with self.assertRaises(ValueError):
            validate_attack_options(profile)
        profile = deepcopy(self.profile)
        profile['army'][0]['housing'] += 1
        with self.assertRaises(ValueError):
            build_draft_context(self.s, profile)
        plan = deepcopy(self.plan)
        plan['army'].append(deepcopy(plan['army'][0]))
        with self.assertRaises(ValueError):
            validate_army_plan(plan, self.profile)

    def test_coordinate_versions_have_identical_public_positions(self):
        old = deepcopy(self.s)
        old['layout'].pop('exp_ver', None)
        for group in ('buildings', 'traps', 'heroFlags', 'obstacles', 'decos'):
            for obj in old['layout'].get(group, []):
                obj['x'] -= 3
                obj['y'] -= 3
        self.assertEqual(build_draft_context(self.s), build_draft_context(old))

    def test_context_is_independent_of_caller_mutation(self):
        before = deepcopy(self.s)
        context = build_draft_context(self.s, self.profile)
        context['attack_options']['army'][0]['level'] = 99
        context['target']['visible_buildings'][0]['position_tiles'][0] = -999
        self.assertEqual(self.s, before)
        self.assertNotEqual(context, build_draft_context(self.s, self.profile))

    def test_sampled_hidden_garrisons_have_identical_public_context(self):
        before = deepcopy(self.s)
        baseline = build_draft_context(self.s)
        for units in ([], [{'type_id': 4000000, 'level': 1, 'count': 1}],
                      [{'type_id': 4000001, 'level': 2, 'count': 3}]):
            sampled = sample_defender_reinforcements(self.s, [{'weight': 1, 'units': units}], seed=42)
            self.assertEqual(build_draft_context(sampled), baseline)
            self.assertEqual(sampled['layout'], self.s['layout'])
            self.assertEqual(sampled['army'], self.s['army'])
            self.assertEqual(sampled['defender']['alliance_units'],
                             [{'id': u['type_id'], 'lvl': u['level']-1, 'cnt': u['count']} for u in units])
        self.assertEqual(self.s, before)

    def test_sampling_validates_capacity_and_all_candidates(self):
        for candidate in ({'weight': 1, 'units': [{'type_id': 4000000, 'level': 1, 'count': 1000}]},
                          {'weight': 0, 'units': [{'type_id': 4000000, 'level': 999, 'count': 1}]},
                          {'weight': float('nan'), 'units': []}):
            with self.assertRaises(ValueError):
                sample_defender_reinforcements(self.s, [{'weight': 1, 'units': []}, candidate])

    def test_sampling_seed_is_local_and_repeatable(self):
        candidates = [{'weight': 1, 'units': []}, {'weight': 2, 'units': [
            {'type_id': 4000000, 'level': 1, 'count': 1}]}]
        self.assertEqual(sample_defender_reinforcements(self.s, candidates, seed=4),
                         sample_defender_reinforcements(self.s, candidates, seed=4))

    def test_structured_api_keeps_draft_and_battle_separate(self):
        self.assertEqual(build_structured_input(self.s, phase='draft'), build_draft_context(self.s))
        frame = {'step': 0, 'clock': 0, 'destruction': 0, 'ended': False, 'entities': [], 'inventory': []}
        self.assertEqual(build_structured_input(self.s, frame)['visibility'], 'omniscient-debug')
        with self.assertRaises(ValueError):
            build_structured_input(self.s, frame, visibility='player-observable')
        with self.assertRaises(ValueError):
            build_structured_input(self.s, phase='draft', visibility='omniscient-debug')
        with self.assertRaises(ValueError):
            build_structured_input(self.s, frame, phase='anything')


if __name__ == '__main__':
    unittest.main()
