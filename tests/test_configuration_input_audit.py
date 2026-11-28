from copy import deepcopy
import unittest
import json
from pathlib import Path
import torch
from test_attack_configuration_input import fixture,observe
from training.spatial_draft import DraftBuilder
from training.spatial_models import SharedSpatialPolicy
from coc_battle.army_plan import validate_army_plan,compile_army_plan,army_plan_from_scenario
from coc_battle.attack_configuration import ATTRIBUTE_KEYS
from coc_battle.spatial import SpatialObserver,SIZE
from original_data_catalog import catalog


def choose(builder,group,ident=None,mode=None):
    o=builder.observation()
    index=next(i for i,r in enumerate(o['resources']) if r['draft_group']==group and (ident is None or r['type_id']==ident) and (mode is None or r.get('hero_mode')==mode))
    builder.apply(o,dict(resource=index,count_index=0))
    return o


class ConfigurationAuditTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.s,self.p=fixture()

    def test_planner_mode_gear_and_capacity_compile_roundtrip(self):
        b=DraftBuilder(self.s,self.p);choose(b,'army',4000059);choose(b,'heroes',28000002)
        before=choose(b,'equipment',90000004);choose(b,'equipment',90000005)
        modes=b.observation();self.assertEqual([r['hero_mode'] for r in modes['resources']],[0,1])
        self.assertNotEqual(modes['resources'][0]['features'],modes['resources'][1]['features'])
        choose(b,'hero_mode',mode=1);choose(b,'reinforcements',4000027);after=b.observation()
        self.assertTrue(any(r['attribute']=='draft_pending_equipment' for r in before['configuration_attributes']))
        gear=next(i for i in after['items'] if i['type_id']==90000004)
        self.assertTrue(gear['selected']);self.assertNotEqual(gear['context_type_index'],0)
        remaining=[r for r in after['configuration_attributes'] if r['attribute']=='capacity_remaining']
        # Key 4 is donated troop capacity, now 35-12 = 23, independent of own camps.
        self.assertEqual(remaining[4]['configuration_features'][9],.23)
        choose(b,'finish');plan=b.plan();compiled=compile_army_plan(self.s,self.p,plan)
        self.assertEqual(compiled['attacker']['hero_modes'],[dict(id=28000002,cnt=1)])
        self.assertEqual(army_plan_from_scenario(compiled)['hero_modes'],plan['hero_modes'])

    def test_cached_and_uncached_drafts_and_history_are_independent(self):
        a=DraftBuilder(self.s,self.p);b=DraftBuilder(self.s,self.p,cache_observation=False)
        previous=a.observation();saved=deepcopy(previous)
        for group,ident in [('army',4000059),('heroes',28000002),('equipment',90000004),('equipment',90000005),('hero_mode',28000002),('reinforcements',26000035)]:
            choose(a,group,ident);choose(b,group,ident)
            x,y=a.observation(),b.observation()
            self.assertEqual(x['items'],y['items']);self.assertEqual(x['configuration_attributes'],y['configuration_attributes'])
        self.assertEqual(previous['items'],saved['items']);self.assertEqual(previous['attack_configuration'],saved['attack_configuration'])

    def test_mode_validation_rejects_wrong_hero_duplicate_and_invalid_value(self):
        plan=army_plan_from_scenario(self.s)
        for rows in ([dict(hero_type_id=28000000,mode=1)],[dict(hero_type_id=28000002,mode=2)],[dict(hero_type_id=28000002,mode=0)]*2):
            other=deepcopy(plan);other['hero_modes']=rows
            with self.assertRaises(ValueError):validate_army_plan(other,self.p)

    def test_subject_binding_does_not_collapse_swapped_hero_states(self):
        a=deepcopy(self.s);b=deepcopy(self.s)
        a['attacker']['hero_states']=[dict(id=28000000,cnt=1),dict(id=28000001,cnt=3)]
        b['attacker']['hero_states']=[dict(id=28000000,cnt=3),dict(id=28000001,cnt=1)]
        model=SharedSpatialPolicy(map_channels=8,residual_blocks=1)
        with torch.no_grad():model.backbone.configuration_item_encoder.weight[:,4].fill_(1.)
        with torch.no_grad():x=model.backbone._encode_inventory_batch([observe(a,self.p)]);y=model.backbone._encode_inventory_batch([observe(b,self.p)])
        self.assertGreater(float((x-y).abs().max()),1e-6)

    def test_public_direction_and_weapon_are_visible_but_hidden_truth_is_not(self):
        a=deepcopy(self.s);sweeper=next(m['id'] for m in catalog('buildings').values() if m['name']=='Air Sweeper')
        a['layout']['buildings'].append(dict(id=500000099,data=sweeper,lvl=0,x=15,y=15,aim_angle=90))
        b=deepcopy(a);b['layout']['buildings'][-1]['aim_angle']=270
        x=observe(a,self.p);y=observe(b,self.p)
        self.assertNotEqual(x['entity_properties'],y['entity_properties'])
        hidden=deepcopy(a);hidden['id']='private-id';hidden['defender']['alliance_units']=[dict(id=4000005,lvl=8,cnt=7)]
        hidden['layout']['traps']=[dict(id=120000000,data=12000000,lvl=1,x=25,y=25)]
        self.assertEqual(x['configuration_attributes'],observe(hidden,self.p)['configuration_attributes'])

    def test_cast_history_exposes_only_executed_commands_with_known_time(self):
        observer=SpatialObserver(self.s,self.p)
        frame=dict(step=100,clock=101,destruction=0,ended=False,inventory=[])
        native=dict(observation_step=100,entities=[],deployment_mask=[1]*(SIZE*SIZE))
        observer.record([dict(kind='spell',data=26000035,result=0,clock=51,x=10,y=20),dict(kind='spell',data=26000035,result=1,clock=52,x=1,y=2)])
        obs=observer.build(frame,native)
        history=[r for r in obs['configuration_attributes'] if r['attribute']=='spell_history']
        self.assertEqual(len(history),1)
        self.assertAlmostEqual(history[0]['configuration_features'][10],50*.016/180)
        changed=deepcopy(self.s);changed['actions']=[dict(kind='spell',data=26000035,step=999,x=30,y=30)]
        other=SpatialObserver(changed,self.p);other.record(observer.command_history)
        self.assertEqual(obs['configuration_attributes'],other.build(frame,native)['configuration_attributes'])

    def test_future_attribute_rows_need_no_model_shape_change(self):
        model=SharedSpatialPolicy(map_channels=8,residual_blocks=1);obs=observe(self.s,self.p)
        before={k:tuple(v.shape) for k,v in model.state_dict().items()}
        expanded=deepcopy(obs);expanded['configuration_attributes']*=2
        with torch.no_grad():model.backbone(expanded)
        self.assertEqual(before,{k:tuple(v.shape) for k,v in model.state_dict().items()})
        self.assertEqual(len(set(ATTRIBUTE_KEYS.values())),len(ATTRIBUTE_KEYS))
        self.assertLess(max(ATTRIBUTE_KEYS.values()),256)
        frozen=json.loads((Path(__file__).parent/'fixtures/attack_configuration_v2_keys.json').read_text())
        self.assertEqual({key:ATTRIBUTE_KEYS[key] for key in frozen},frozen)

if __name__=='__main__':unittest.main()
