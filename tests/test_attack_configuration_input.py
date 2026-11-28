"""Own configuration is observable, learnable, and legacy weights keep behavior."""
from copy import deepcopy
import unittest
import numpy as np
import torch
from coc_battle.attack_configuration import GLOBAL_FIELDS, ITEM_FIELDS
from coc_battle.spatial import SpatialObserver, SIZE
from coc_battle.army_plan import compile_army_plan
from training.curriculum import make_task
from training.layout_tasks import reinforced_attack_profile
from training.spatial_models import SharedSpatialPolicy
from training.shared_learner import SharedPPOLearner
from training.observation_transport import inference_observation


def fixture():
    s,_=make_task();p=reinforced_attack_profile(11)
    plan=dict(army=[dict(type_id=4000059,count=8),dict(type_id=4000005,count=4)],
              spells=[dict(type_id=26000002,count=3),dict(type_id=26000005,count=5)],
              heroes=[dict(type_id=i,count=1) for i in (28000000,28000001,28000002)],
              reinforcements=[dict(type_id=4000052,count=1),dict(type_id=26000035,count=2),dict(type_id=4000027,count=2),dict(type_id=4000083,count=1)],
              equipment=[dict(hero_type_id=h,item_type_ids=ids) for h,ids in ((28000000,[90000000,90000001]),(28000001,[90000002,90000003]),(28000002,[90000004,90000005]))])
    return compile_army_plan(s,p,plan),p


def observe(s,p):
    return SpatialObserver(s,p).build(dict(step=0,destruction=0,ended=False,inventory=[]),
        dict(observation_step=0,entities=[],deployment_mask=[1]*(SIZE*SIZE)))


class ConfigurationInputTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.s,self.p=fixture()

    def test_hero_configuration_and_capacity_counterfactuals(self):
        base=observe(self.s,self.p)
        changed=deepcopy(self.s);a=changed['attacker'];a['hero_modes']=[dict(id=28000002,cnt=1)];a['hero_states']=[dict(id=28000002,cnt=1)];a['hero_health']=[dict(id=28000002,cnt=100)];a['home_village_hero_line_up']=[28000002,28000001,28000000]
        new=observe(changed,self.p)
        hero=lambda o:next(r for r in o['items'] if r['kind']=='hero' and r['type_id']==28000002)
        f=dict(zip(ITEM_FIELDS,hero(new)['configuration_features']))
        self.assertEqual(f['hero_mode'],1);self.assertEqual(f['hero_mode_explicit'],1)
        self.assertEqual(f['hero_state'],.25);self.assertEqual(f['hero_health_known'],1)
        self.assertEqual(f['lineup_position'],.25)
        self.assertNotEqual(hero(base)['configuration_features'],hero(new)['configuration_features'])
        cfg=dict(zip(GLOBAL_FIELDS,new['attack_configuration']['features']))
        self.assertEqual(cfg['castle_level'],7/20);self.assertEqual(cfg['reinforcement_housing'],35/100)
        self.assertEqual(cfg['reinforcement_spell_housing'],2/20)

    def test_equipment_ownership_slots_and_donations_reach_items(self):
        obs=observe(self.s,self.p)
        gear=next(i for i in obs['items'] if i['type_id']==90000004)
        self.assertTrue(gear['selected']);self.assertNotEqual(gear['context_type_index'],0)
        f=dict(zip(ITEM_FIELDS,gear['configuration_features']))
        self.assertEqual(f['equipment_slot_known'],1)
        donations={i['type_id']:i for i in obs['items'] if i['source']=='donated'}
        self.assertEqual((donations[4000027]['level'],donations[4000027]['selected']),(5,2))
        self.assertEqual((donations[4000083]['level'],donations[4000083]['selected']),(6,1))
        self.assertEqual((donations[4000052]['level'],donations[4000052]['selected']),(3,1))
        self.assertEqual((donations[26000035]['level'],donations[26000035]['selected']),(4,2))
        packed=inference_observation(obs)
        self.assertEqual(packed['attack_configuration'],obs['attack_configuration'])
        self.assertEqual(packed['items'],obs['items'])

    def test_zero_adapter_legacy_parity_and_strict_errors(self):
        model=SharedSpatialPolicy(map_channels=8,residual_blocks=1)
        state={k:v.clone() for k,v in model.state_dict().items() if '.configuration_' not in k}
        model.load_state_dict(state,strict=True)
        obs=observe(self.s,self.p);old=deepcopy(obs);old.pop('attack_configuration')
        for i in old['items']:i.pop('configuration_features')
        with torch.no_grad():
            a=model.backbone(obs)[0];b=model.backbone(old)[0]
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        state.pop('backbone.types.weight')
        with self.assertRaises(RuntimeError):model.load_state_dict(state,strict=True)

    def test_new_input_has_gradients_and_can_change_network_output(self):
        model=SharedSpatialPolicy(map_channels=8,residual_blocks=1)
        s=deepcopy(self.s);s['attacker']['hero_modes']=[dict(id=28000002,cnt=1)]
        a=observe(self.s,self.p);b=observe(s,self.p)
        model.backbone(b)[0].sum().backward()
        self.assertGreater(float(model.backbone.configuration_item_encoder.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.backbone.configuration_global_encoder.weight.grad.abs().sum()),0)
        with torch.no_grad():model.backbone.configuration_item_encoder.weight[:,0].fill_(.5)
        with torch.no_grad():aa=model.backbone(a)[0];bb=model.backbone(b)[0]
        self.assertGreater(float((aa-bb).abs().max()),1e-6)

    def test_legacy_optimizer_keeps_moments_and_initializes_new_slots(self):
        model=SharedSpatialPolicy(map_channels=8,residual_blocks=1)
        excluded={id(model.backbone.configuration_item_encoder.weight),id(model.backbone.configuration_global_encoder.weight)}
        old=torch.optim.Adam([dict(params=[p for p in model.backbone.parameters() if id(p) not in excluded],lr=1e-4),dict(params=list(model.draft.parameters())+list(model.combat.parameters()),lr=3e-4)])
        first=next(model.backbone.parameters());first.sum().backward();old.step();old.zero_grad()
        saved=deepcopy(old.state_dict());learner=SharedPPOLearner(model)
        learner.optimizer.load_state_dict(saved)
        torch.testing.assert_close(learner.optimizer.state[first]['exp_avg'],old.state[first]['exp_avg'])
        self.assertNotIn(model.backbone.configuration_item_encoder.weight,learner.optimizer.state)
        self.assertEqual(learner.optimizer.param_groups[0]['lr'],1e-4)

if __name__=='__main__':unittest.main()
