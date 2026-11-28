import unittest
from training.curriculum import make_task
from training.layout_tasks import reinforced_attack_profile
from training.spatial_draft import DraftBuilder
from coc_battle.entity_schema import registry_manifest

class EntitySetDraftTest(unittest.TestCase):
    def test_skipping_legacy_fields_preserves_complete_legal_draft(self):
        from unittest.mock import patch
        scenario,_=make_task();scenario['policy_entity_set_draft']=True
        profile=reinforced_attack_profile(11)
        fast=DraftBuilder(scenario,profile);old=DraftBuilder(scenario,profile,legacy_fields=True)
        priority={'heroes':0,'equipment':1,'hero_mode':2,'army':3,'spells':4,'reinforcements':5,'finish':6}
        for _ in range(600):
            with patch('training.spatial_draft.item_features',side_effect=AssertionError('legacy feature work')),\
                 patch('training.spatial_draft.capacity_attributes',side_effect=AssertionError('legacy capacity work')):
                a=fast.observation()
            b=old.observation()
            self.assertEqual(a['typed_entities'],b['typed_entities'])
            fields=('kind','type_id','count_mask','draft_group','hero_type_id','hero_mode')
            self.assertEqual([{k:r.get(k) for k in fields} for r in a['resources']],
                             [{k:r.get(k) for k in fields} for r in b['resources']])
            i=min(range(len(a['resources'])),key=lambda j:priority[a['resources'][j]['draft_group']])
            count=max(j for j,allowed in enumerate(a['resources'][i]['count_mask']) if allowed)
            action=dict(resource=i,count_index=count)
            fast.apply(a,action);old.apply(b,action)
            if fast.done:
                self.assertEqual(fast.plan(),old.plan());break
        else:self.fail('Draft did not finish')

    def test_snapshot_changes_and_candidate_alignment(self):
        scenario, _ = make_task()
        scenario['policy_entity_set_draft'] = True
        builder = DraftBuilder(scenario, reinforced_attack_profile(11))
        before = builder.observation()
        payload = before['typed_entities']
        self.assertEqual(payload['registry_hash'], registry_manifest()['sha256'])
        self.assertEqual(len(payload['entities']), len(before['entities']))
        i = next(i for i, row in enumerate(before['entities']) if row['category'] == 'building')
        row = before['entities'][i]
        attrs = {a['key']: a['raw_value'] for a in payload['entities'][i]['attributes']}
        self.assertAlmostEqual(attrs['x'], (row['position'][0] + row['footprint'][0] / 2) / 50)
        self.assertAlmostEqual(attrs['y'], (row['position'][1] + row['footprint'][1] / 2) / 50)
        self.assertEqual(len(payload['operations']), len(before['resources']))
        idx = next(i for i, r in enumerate(before['resources']) if r['draft_group']=='army')
        ident = before['resources'][idx]['type_id']
        builder.apply(before, dict(resource=idx, count_index=0))
        after = builder.observation()
        old = next(n for n in payload['resources'] if n['type_id']==ident)
        new = next(n for n in after['typed_entities']['resources'] if n['type_id']==ident)
        def selected(n): return next(a['raw_value'] for a in n['attributes'] if a['key']=='selected')
        self.assertEqual(selected(old), 0)
        self.assertEqual(selected(new), 1)
        self.assertNotEqual(payload['context']['attributes'], after['typed_entities']['context']['attributes'])

class CurrentStateTest(unittest.TestCase):
    def test_previous_operation_is_removed_without_mutating_source(self):
        from coc_battle.entity_draft_observation import current_battle_observation
        from coc_battle.entity_observation import node
        from coc_battle.entity_schema import attr
        previous = node(kind='context', attributes=[attr('previous_kind', category='operation:wait')])
        context = node(kind='context', attributes=[attr('elapsed_seconds', 2), attr('previous_ticks', 8),
                                                   attr('previous_x', .3)], children=[previous])
        building = node(kind='building', attributes=[attr('x', .2, normalized=True), attr('y', .3, normalized=True), attr('width', 4), attr('height', 2)])
        unit = node(kind='unit', attributes=[attr('x', .4, normalized=True), attr('y', .5, normalized=True)])
        payload = dict(context=context, entities=[building, unit], operations=[node(kind='resource', attributes=[attr('previous_ticks',8)])])
        result = current_battle_observation(payload)
        self.assertEqual([x['key'] for x in result['context']['attributes']], ['elapsed_seconds'])
        self.assertEqual(result['context']['configuration'], [])
        self.assertEqual(len(context['attributes']), 3)
        self.assertEqual(result['operations'][0]['attributes'][0]['raw_value'], 8)
        coords = {a['key']: a['raw_value'] for a in result['entities'][0]['attributes']}
        self.assertAlmostEqual(coords['x'], .24)
        self.assertAlmostEqual(coords['y'], .32)
        self.assertEqual(building['attributes'][0]['raw_value'], .2)
        self.assertIs(result['entities'][1], unit)

class EquipmentBindingTest(unittest.TestCase):
    def test_pending_and_selected_equipment_belong_to_hero(self):
        scenario, _ = make_task()
        scenario['policy_entity_set_draft'] = True
        builder = DraftBuilder(scenario, reinforced_attack_profile(11))
        first = builder.observation()
        hero_index = next(i for i,r in enumerate(first['resources']) if r['draft_group']=='heroes')
        hero_id = first['resources'][hero_index]['type_id']
        builder.apply(first, dict(resource=hero_index,count_index=0))
        pending = builder.observation()
        index = next(i for i,r in enumerate(pending['resources']) if r['draft_group']=='equipment')
        self.assertEqual(pending['resources'][index]['hero_type_id'],hero_id)
        operation = pending['typed_entities']['operations'][index]
        self.assertTrue(any(child['type_id']==hero_id for child in operation['configuration']))
        gear_id = pending['resources'][index]['type_id']
        builder.apply(pending,dict(resource=index,count_index=0))
        after = builder.observation()
        hero = next(r for r in after['typed_entities']['resources'] if r['type_id']==hero_id)
        self.assertTrue(any(child['type_id']==gear_id and child['role']=='equipment' for child in hero['configuration']))
        old_hero = next(r for r in pending['typed_entities']['resources'] if r['type_id']==hero_id)
        self.assertFalse(any(child['type_id']==gear_id and child['role']=='equipment' for child in old_hero['configuration']))

if __name__=='__main__': unittest.main()
