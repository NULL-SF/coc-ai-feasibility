"""Permanent attack choices, native bindings and exact actor/replay inputs."""
from copy import deepcopy
import unittest
import torch
from coc_battle import compile_army_plan, validate_army_plan, validate_attack_options
from coc_battle.army_plan import army_plan_from_scenario
from coc_battle.profiles import attack_options_from_scenario
from coc_battle.spatial import SpatialObserver
from coc_battle.entity_observation import public_definition
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from training.spatial_draft import DraftBuilder
from training.entity_set_policy import EntitySetPolicy
from training.observation_transport import prepare_entity_set_draft
from offense_options import super_rules, pet_options
from extended_scenario import validate_scenario
from donation_levels import donation_level, native_donation_level


def choose(builder, group, ident=None):
    obs=builder.observation()
    i=next(i for i,r in enumerate(obs['resources'])
           if r['draft_group']==group and (ident is None or r['type_id']==ident))
    builder.apply(obs,dict(resource=i,count_index=0))
    return obs


def plan_with_pet(pet=73000000):
    return dict(army=[dict(type_id=4000000,count=10)],
        heroes=[dict(type_id=28000000,count=1)],
        equipment=[dict(hero_type_id=28000000,item_type_ids=[90000000,90000001])],
        pets=[dict(hero_type_id=28000000,pet_type_id=pet)])


class PermanentOffenseTests(unittest.TestCase):
    def setUp(self):
        self.scenario,_=make_task()

    def test_all_townhall_unlocks_and_secondary_pets(self):
        expected={14:4,15:8,16:10,17:11,18:12}
        for th in range(1,19):
            profile=permanent_attack_profile(th)
            self.assertEqual(len(profile['pets']),expected.get(th,0))
            self.assertNotIn(73000005,{o['type_id'] for o in profile['pets']})
            if th<11:self.assertFalse(any(o['type_id'] in super_rules() for o in profile['army']))
            if th==18:self.assertEqual(sum(o['type_id'] in super_rules() for o in profile['army']),17)

    def test_pets_compile_and_fixed_inventory_roundtrip(self):
        p=permanent_attack_profile(14);plan=plan_with_pet()
        compiled=compile_army_plan(self.scenario,p,plan)
        self.assertEqual(compiled['attacker']['pets'],[28000000,73000000])
        self.assertEqual(next(o['cnt'] for o in compiled['attacker']['pet_upgrades'] if o['id']==73000000),9)
        restored=army_plan_from_scenario(compiled)
        self.assertEqual(restored['pets'],plan['pets'])
        fixed=attack_options_from_scenario(compiled)
        self.assertEqual(validate_army_plan(restored,fixed)['pets'],plan['pets'])
        self.assertEqual(compiled['layout'],self.scenario['layout'])
        self.assertEqual(compiled.get('defender'),self.scenario.get('defender'))

    def test_cannot_inherit_pet_from_previous_plan(self):
        p=permanent_attack_profile(14)
        old=compile_army_plan(self.scenario,p,plan_with_pet())
        plan=plan_with_pet();plan.pop('pets')
        new=compile_army_plan(old,p,plan)
        self.assertEqual(new['attacker']['pets'],[])

    def test_unavailable_duplicate_and_unselected_pet_bindings_rejected(self):
        p=permanent_attack_profile(14)
        for bindings in ([dict(hero_type_id=28000000,pet_type_id=73000004)],
                         [dict(hero_type_id=28000001,pet_type_id=73000000)],
                         plan_with_pet()['pets']*2):
            plan=plan_with_pet();plan['pets']=bindings
            with self.assertRaises(ValueError):validate_army_plan(plan,p)
        p=permanent_attack_profile(13);p['pets']=[dict(type_id=73000000,level=1)]
        with self.assertRaises(ValueError):validate_attack_options(p)
        p=permanent_attack_profile(14);p['pets'][0]['level']=11
        with self.assertRaises(ValueError):validate_attack_options(p)

    def test_native_pair_orientation_and_duplicate_heroes_rejected(self):
        p=permanent_attack_profile(14);s=compile_army_plan(self.scenario,p,plan_with_pet())
        for pairs in ([73000000,28000000],[28000000],
                      [28000000,73000000,28000000,73000001]):
            bad=deepcopy(s);bad['attacker']['pets']=pairs
            with self.assertRaises(ValueError):validate_scenario(bad)

    def test_draft_pet_binding_skip_and_unique_inventory(self):
        s=dict(self.scenario,policy_entity_set_draft=True)
        b=DraftBuilder(s,permanent_attack_profile(14))
        choose(b,'heroes',28000000);choose(b,'equipment');choose(b,'equipment')
        before=b.observation()
        operation=next(o for o,r in zip(before['typed_entities']['operations'],before['resources']) if r['draft_group']=='pets')
        self.assertTrue(any(c['type_id']==28000000 for c in operation['configuration']))
        choose(b,'pets',73000000)
        after=b.observation()
        hero=next(o for o in after['typed_entities']['resources'] if o['type_id']==28000000)
        self.assertTrue(any(c['type_id']==73000000 for c in hero['configuration']))
        choose(b,'heroes',28000001);choose(b,'equipment');choose(b,'equipment')
        options=b.observation()['resources']
        self.assertFalse(any(r['type_id']==73000000 for r in options))
        choose(b,'pet_skip');choose(b,'army',4000000);choose(b,'finish')
        self.assertEqual(b.plan()['pets'],plan_with_pet()['pets'])

    def test_pets_reach_battle_hero_and_do_not_create_deployment_actions(self):
        p=permanent_attack_profile(14);s=compile_army_plan(self.scenario,p,plan_with_pet())
        s.update(policy_input_encoding='typed-entities-v1',policy_entity_set_current=True)
        obs=SpatialObserver(s,p).build(dict(step=0,ended=False,destruction=0,inventory=[]),
            dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
        hero=next(r for r in obs['typed_entities']['resources'] if r['type_id']==28000000)
        def contains(n,ident):return n['type_id']==ident or any(contains(c,ident) for c in n['configuration'])
        self.assertTrue(contains(hero,73000000))
        self.assertFalse(any(r['type_id']//1000000==73 for r in obs['resources']))

    def test_super_limit_masks_new_types_but_keeps_existing_and_donated(self):
        b=DraftBuilder(self.scenario,permanent_attack_profile(18))
        choose(b,'army',4000026);choose(b,'army',4000027)
        obs=b.observation()
        own={r['type_id'] for r in obs['resources'] if r['draft_group']=='army'}
        self.assertIn(4000026,own);self.assertIn(4000027,own);self.assertNotIn(4000029,own)
        self.assertTrue(any(r['draft_group']=='reinforcements' and r['type_id']==4000029 for r in obs['resources']))
        invalid=dict(army=[dict(type_id=i,count=1) for i in (4000026,4000027,4000029)])
        with self.assertRaisesRegex(ValueError,'super troop'):validate_army_plan(invalid,b.profile)
        compiled=compile_army_plan(self.scenario,b.profile,dict(army=[dict(type_id=4000026,count=1)]))
        self.assertEqual(compiled['army'][0]['data'],4000026)

    def test_super_donation_native_level_offset_roundtrip(self):
        p=permanent_attack_profile(18)
        for troop in p['reinforcements']:
            ident=troop['type_id']
            if ident not in super_rules():continue
            plan=dict(army=[dict(type_id=4000000,count=1)],reinforcements=[dict(type_id=ident,count=1)])
            compiled=compile_army_plan(self.scenario,p,plan)
            row=compiled['attacker']['alliance_units'][0]
            self.assertEqual(donation_level(ident,row['lvl']),troop['level'])
            fixed=attack_options_from_scenario(compiled)
            self.assertEqual(fixed['reinforcements'][0]['level'],troop['level'])
        self.assertEqual(native_donation_level(4000026,9),5)
        self.assertEqual(donation_level(4000026,5),9)

    def test_hero_slots_and_pet_uniqueness_across_selected_heroes(self):
        for th in range(1,19):
            p=permanent_attack_profile(th);b=DraftBuilder(self.scenario,p)
            slots=p['capacities']['hero_slots']
            for hero in p['heroes'][:slots]:
                choose(b,'heroes',hero['type_id']);choose(b,'equipment');choose(b,'equipment')
                if any(r['draft_group']=='hero_mode' for r in b.observation()['resources']):choose(b,'hero_mode')
                if any(r['draft_group']=='pet_skip' for r in b.observation()['resources']):choose(b,'pet_skip')
            self.assertFalse(any(r['draft_group']=='heroes' for r in b.observation()['resources']))
            self.assertEqual(len(b.selected['heroes']),slots)

    def test_pet_sampling_numeric_replay_and_parameter_shapes(self):
        torch.set_num_threads(1)
        b=DraftBuilder(dict(self.scenario,policy_entity_set_draft=True),permanent_attack_profile(14))
        choose(b,'heroes',28000000);choose(b,'equipment');choose(b,'equipment')
        obs=b.observation();packed=prepare_entity_set_draft(obs,{})
        model=EntitySetPolicy(layers=1,query_chunk=128)
        index=next(i for i,r in enumerate(obs['resources']) if r['draft_group']=='pets')
        action=dict(resource=index,count_index=0)
        raw=model.draft.evaluate_batch([obs],[action])[0]
        replay=model.draft.evaluate_batch([packed],[action])[0]
        torch.testing.assert_close(raw,replay,atol=1e-6,rtol=1e-5)
        (-replay.mean()).backward()
        self.assertTrue(torch.isfinite(replay).all())
        self.assertGreater(float(model.backbone.typed_encoder.types.weight.grad.abs().sum()),0.)


if __name__=='__main__':unittest.main()
