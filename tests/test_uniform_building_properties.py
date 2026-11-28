"""Geared defenses and all pinned main-village buildings share one contract."""
from copy import deepcopy
from pathlib import Path
import coc_battle
from coc_battle.attack_configuration import ATTRIBUTE_KEYS
import json,math,unittest
import torch
import coc_battle
from original_data_catalog import catalog,level_value
from coc_battle.building_properties import properties,attach_properties,BASE_FIELDS,ALT_FIELDS,normalized
from coc_battle.draft_context import build_draft_context
from training.spatial_models import SharedSpatialPolicy
from training.observation_transport import inference_observation
from test_attack_configuration_input import fixture,observe

class UniformBuildingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.s,self.p=fixture()

    def test_all_main_building_levels_have_finite_fixed_width_properties(self):
        checked=0
        for meta in catalog('buildings').values():
            if level_value(meta,0,'VillageType','0')!='0':continue
            for level in range(1,len(meta['rows'])+1):
                rows=properties(meta['id'],level)
                self.assertTrue(rows)
                for row in rows:
                    self.assertEqual(len(row['features']),12);self.assertEqual(len(row['configuration_features']),16)
                    self.assertTrue(all(math.isfinite(x) for x in row['configuration_features']))
                    self.assertEqual(row['type_id'],meta['id']);self.assertEqual(row['source'],'public-building')
                checked+=1
        self.assertGreater(checked,0)
        frozen=json.loads((Path(__file__).parent/'fixtures/attack_configuration_v3_keys.json').read_text())
        self.assertEqual({k:ATTRIBUTE_KEYS[k] for k in frozen},frozen)

    def test_cannon_gear_and_alt_stats_are_not_conflated(self):
        a=properties(1000008,15,0,False);b=properties(1000008,15,1,False);c=properties(1000008,15,1,True)
        self.assertNotEqual(a,b);self.assertNotEqual(b,c)
        meta=catalog('buildings')[1000008]
        alt=next(r for r in c if r['attribute']=='building_alt_0')
        self.assertEqual(alt['configuration_features'][8],normalized(level_value(meta,14,'AltDPS')))
        self.assertEqual(alt['configuration_features'][10],normalized(level_value(meta,14,'AltAttackRange')))

    def test_instance_binding_survives_shared_type_and_packed_transport(self):
        s=deepcopy(self.s)
        for i,(x,gear) in enumerate([(10,0),(30,1)]):s['layout']['buildings'].append(dict(id=500000020+i,data=1000008,lvl=14,x=x,y=15,gear=gear,attack_mode=False))
        a=observe(s,self.p);s['layout']['buildings'][-1]['gear']=0;s['layout']['buildings'][-2]['gear']=1;b=observe(s,self.p)
        model=SharedSpatialPolicy(map_channels=8,residual_blocks=1)
        with torch.no_grad():model.backbone.configuration_item_encoder.weight.fill_(.05)
        with torch.no_grad():
            _,ma=model.backbone(a);_,mb=model.backbone(b);_,mp=model.backbone(inference_observation(a))
        self.assertGreater(float((ma-mb).abs().max()),1e-6)
        torch.testing.assert_close(ma,mp,atol=0,rtol=0)
        self.assertNotEqual(a['entity_properties'],b['entity_properties'])
        original=s['layout']['buildings'][-1]
        frame=dict(step=0,clock=1,destruction=0,ended=False,inventory=[])
        native=dict(observation_step=0,deployment_mask=[1]*2500,entities=[dict(id=original['id'],data=1000008,kind=0,team=1,x_raw=35*512,y_raw=15*512,level=14)])
        from coc_battle.spatial import SpatialObserver
        live=SpatialObserver(s,self.p).build(frame,native)
        moved=next(r for r in live['entities'] if r['type_id']==1000008 and r['position'][0]==35)
        self.assertEqual(moved['level'],14)
        before={k:v.shape for k,v in model.state_dict().items()};model.backbone(b)
        self.assertEqual(before,{k:v.shape for k,v in model.state_dict().items()})

    def test_same_property_set_is_shared_without_losing_instances(self):
        s=deepcopy(self.s)
        for i in range(20):s['layout']['buildings'].append(dict(id=500000050+i,data=1000010,lvl=5,x=10+i,y=15))
        obs=observe(s,self.p);walls=[p for p in obs['entity_properties'] if p['rows'][0]['type_id']==1000010]
        self.assertEqual(len(walls),1);self.assertEqual(len(walls[0]['entity_indices']),20)

    def test_spell_tower_weapon_selector_and_supercharge_alias_are_visible(self):
        s=deepcopy(self.s);s['layout']['buildings'].append(dict(id=500000099,data=1000072,lvl=2,x=15,y=15,wp_lvl=2))
        a=observe(s,self.p);s['layout']['buildings'][-1]['wp_lvl']=0;b=observe(s,self.p)
        self.assertNotEqual(a['entity_properties'],b['entity_properties'])
        original=s['layout']['buildings'][-1]
        frame=dict(step=0,clock=1,destruction=0,ended=False,inventory=[])
        native=dict(observation_step=0,deployment_mask=[1]*2500,entities=[dict(id=original['id'],data=1000008,kind=0,team=1,x_raw=35*512,y_raw=15*512,level=14)])
        from coc_battle.spatial import SpatialObserver
        live=SpatialObserver(s,self.p).build(frame,native)
        moved=next(r for r in live['entities'] if r['type_id']==1000008 and r['position'][0]==35)
        self.assertEqual(moved['level'],14)
        tower=next(v for v in a['entity_properties'] if v['rows'][0]['type_id']==1000072)
        self.assertTrue(any(r['attribute'].startswith('building_weapon_stats_') for r in tower['rows']))
        s['layout']['buildings'][-1]=dict(id=500000099,data=1000013,lvl=16,x=15,y=15,m_currentMiniLevel=1)
        context=build_draft_context(s,self.p)
        self.assertEqual(next(v for v in context['target']['visible_buildings'] if v['type_id']==1000013)['mini_level'],2)

if __name__=='__main__':unittest.main()
