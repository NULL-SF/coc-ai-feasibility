"""Spatial conservation, visibility, legality and conditional PPO feedback."""
from copy import deepcopy
import unittest
import numpy as np
import torch
from coc_battle.spatial import SpatialObserver,native_actions,CHANNELS,SIZE
from training.curriculum import make_task
from training.spatial_models import SpatialActorCritic
from training.spatial_learner import SpatialPPOLearner

class SpatialTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.s,self.p=make_task()
        self.frame={'step':8,'destruction':0,'ended':False,'inventory':[dict(data=4000000,count=6,level=1)]}
        self.native={'observation_step':8,'entities':[],'deployment_mask':[1]*(SIZE*SIZE)}
    def unit(self,ident,*,data=4000000,team=0,x=1.2,y=2.4,hp=100,level=1):
        return dict(id=ident,data=data,kind=1,team=team,x_raw=int(x*512),y_raw=int(y*512),hp_raw=hp,max_hp_raw=200,level=level)
    def observe(self):return SpatialObserver(self.s,self.p).build(self.frame,self.native)
    def test_overlapping_units_accumulate_and_keep_every_row(self):
        self.native['entities']=[self.unit(i,hp=100+i) for i in range(20)]
        o=self.observe();self.assertEqual(o['grid'][7,2,1],20)
        self.assertAlmostEqual(float(o['grid'][10].sum()),sum(100+i for i in range(20))/1000,places=5)
        self.assertEqual(sum(r['category']=='unit' for r in o['entities']),20)
        self.assertEqual(len([r for r in o['entities'] if r['category']=='unit']),20)
    def test_recalled_units_leave_field_and_redeployment_has_no_teleport_velocity(self):
        observer=SpatialObserver(self.s,self.p)
        self.native['entities']=[self.unit(1),self.unit(2)]
        observer.build(self.frame,self.native)
        self.native['recalled_groups']=[dict(source='army',index=0,units=[dict(id=1,data=4000000)])]
        o=observer.build(self.frame,self.native)
        self.assertEqual(sum(r['category']=='unit' for r in o['entities']),1)
        self.assertEqual(float(o['grid'][7].sum()),1)
        self.assertNotIn((1,4000000),observer.previous_positions)
        self.native['recalled_groups']=[]
        self.frame['step']=16;self.native['observation_step']=16
        self.native['entities'][0]['x_raw']=20*512
        o=observer.build(self.frame,self.native)
        self.assertEqual(sum(r['category']=='unit' for r in o['entities']),2)
        self.assertEqual(observer.motion_cache[(1,4000000)][1],[0.,0.])

    def test_opposing_same_type_different_levels_stay_separate(self):
        self.native['entities']=[self.unit(1),self.unit(2,team=1,level=2)]
        o=self.observe();self.assertEqual(o['grid'][7,2,1],1);self.assertEqual(o['grid'][8,2,1],1)
        self.assertEqual([r['level'] for r in o['entities'] if r['category']=='unit'],[1,2])
    def test_unknown_hp_is_not_death(self):
        u=self.unit(1);del u['hp_raw'];del u['max_hp_raw'];self.native['entities']=[u]
        o=self.observe();self.assertEqual(o['grid'][7].sum(),1);self.assertEqual(o['grid'][13].sum(),0)
    def test_dead_units_not_counted_as_live(self):
        self.native['entities']=[self.unit(1,hp=0)];self.assertEqual(self.observe()['grid'][7].sum(),0)
    def test_hidden_entities_do_not_leak_until_native_reveal(self):
        hidden=self.unit(1,data=1000019,team=1);trap=self.unit(2,data=12000000,team=1)
        self.native['entities']=[hidden,trap];o=self.observe()
        self.assertFalse(any(r['type_id'] in (1000019,12000000) for r in o['entities']))
        hidden['revealed']=True;trap['revealed']=True;o=self.observe()
        self.assertTrue(any(r['type_id']==1000019 for r in o['entities']))
        self.assertEqual(o['grid'][16].sum(),1)
    def test_legal_cell_and_count_checks_and_wait(self):
        self.native['deployment_mask']=[0]*(SIZE*SIZE);self.native['deployment_mask'][200]=1
        o=self.observe();ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='troop')
        a=native_actions(o,dict(resource=ri,cell=200,count_index=2))
        self.assertEqual(len(a),4);self.assertEqual(a[0]['x'],0.5);self.assertEqual(a[0]['y'],4.5)
        with self.assertRaises(ValueError):native_actions(o,dict(resource=ri,cell=201,count_index=0))
        with self.assertRaises(ValueError):native_actions(o,dict(resource=ri,cell=200,count_index=3))
        self.assertEqual(native_actions(o,dict(resource=0,count_index=0)),[])
    def test_same_step_observation_is_idempotent(self):
        observer=SpatialObserver(self.s,self.p)
        self.native['entities']=[self.unit(1)]
        observer.build(self.frame,self.native)
        self.frame['step']=16;self.native['observation_step']=16
        self.native['entities'][0]['x_raw']+=64
        first=observer.build(self.frame,self.native);second=observer.build(self.frame,self.native)
        self.assertTrue(np.array_equal(first['grid'],second['grid']))
        self.assertEqual(first['entities'],second['entities'])

    def test_unload_requires_selected_living_unit_not_an_effect(self):
        observer=SpatialObserver(self.s,self.p)
        item=dict(kind='siege',type_id=4000051,type_index=1,source='army',remaining=0,selected=0,features=[0.]*12)
        row=dict(type_id=4000051,team=0,hp=100,category='unit')
        for selected,category,expected in [(0,'unit',False),(1,'effect',False),(1,'unit',True)]:
            item['selected']=selected;row['category']=category
            resources=observer._resources([item],[row],np.ones((SIZE,SIZE),bool),dict(ended=False),{})
            self.assertEqual(any(r['kind']=='unload' for r in resources),expected)

    def test_stale_native_state_rejected(self):
        self.native['observation_step']=7
        with self.assertRaises(ValueError):self.observe()
    def test_map_preserves_different_wall_geometry(self):
        s=deepcopy(self.s)
        s['layout']['buildings'] += [dict(id=500000002,data=1000010,lvl=0,x=10,y=10)]
        a=SpatialObserver(s,self.p).build(phase='draft');s['layout']['buildings'][-1]['x']=11
        b=SpatialObserver(s,self.p).build(phase='draft');self.assertFalse(np.array_equal(a['grid'],b['grid']))
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_gpu_conditional_logprob_replay_and_update(self):
        model=SpatialActorCritic().cuda();obs=self.observe()
        action,lp,value,_=model.act(obs)
        replay,_,_,_=model.evaluate(obs,action)
        self.assertAlmostEqual(float(replay.detach()),lp,places=5)
        learner=SpatialPPOLearner(model,epochs=1)
        update=learner.update([dict(policy_version=0,steps=[dict(observation=obs,action=action,log_prob=lp,value=value,ticks=8,reward=1.,terminated=True)])])
        self.assertGreater(update['parameter_delta_norm'],0)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_permutation_invariance_and_overlap_sensitivity(self):
        model=SpatialActorCritic(draft=True).cuda()
        self.native['entities']=[self.unit(1),self.unit(2,level=2)]
        obs=self.observe()
        with torch.no_grad():a=model.encode(obs)[0]
        obs['entities'].reverse()
        with torch.no_grad():b=model.encode(obs)[0]
        self.assertTrue(torch.allclose(a,b,atol=1e-5))
        self.native['entities'].append(self.unit(3));more=self.observe()
        with torch.no_grad():c=model.encode(more)[0]
        self.assertFalse(torch.allclose(a,c))


class DraftTests(unittest.TestCase):
    def test_generic_planner_masks_capacity_and_finishes_valid_plan(self):
        from training.spatial_draft import DraftBuilder
        from coc_battle import validate_army_plan
        s,p=make_task(budget=6);b=DraftBuilder(s,p);o=b.observation()
        self.assertFalse(any(r['draft_group']=='finish' for r in o['resources']))
        i=next(i for i,r in enumerate(o['resources']) if r['type_id']==4000000)
        self.assertEqual(o['resources'][i]['count_mask'],[True,True,True,False])
        b.apply(o,dict(resource=i,count_index=2));o=b.observation()
        i=next(i for i,r in enumerate(o['resources']) if r['type_id']==4000001)
        self.assertEqual(o['resources'][i]['count_mask'],[True,True,False,False])
        b.apply(o,dict(resource=i,count_index=1));o=b.observation()
        self.assertEqual(len(o['resources']),1);b.apply(o,dict(resource=0,count_index=0))
        self.assertEqual(sum(x['count'] for x in b.plan()['army']),6)
        self.assertEqual(validate_army_plan(b.plan(),p),b.plan())
    def test_hero_requires_two_distinct_compatible_owned_items(self):
        import json
        from pathlib import Path
        from coc_battle import attack_options_from_scenario
        from training.spatial_draft import DraftBuilder
        s=json.loads((Path(__file__).resolve().parents[1]/'android-runtime/input-levels-audit/mixed-scenario.json').read_text())
        p=attack_options_from_scenario(s);b=DraftBuilder(s,p);o=b.observation()
        i=next(i for i,r in enumerate(o['resources']) if r['draft_group']=='heroes')
        b.apply(o,dict(resource=i,count_index=0));chosen=[]
        for _ in range(2):
            o=b.observation();self.assertTrue(all(r['draft_group']=='equipment' for r in o['resources']))
            self.assertFalse(any(r['type_id'] in chosen for r in o['resources']))
            chosen.append(o['resources'][0]['type_id']);b.apply(o,dict(resource=0,count_index=0))
        o=b.observation();i=next(i for i,r in enumerate(o['resources']) if r['draft_group']=='army')
        b.apply(o,dict(resource=i,count_index=0));o=b.observation();i=next(i for i,r in enumerate(o['resources']) if r['draft_group']=='finish')
        b.apply(o,dict(resource=i,count_index=0));self.assertEqual(len(b.plan()['equipment'][0]['item_type_ids']),2)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_gpu_generic_planning_credit_reaches_early_choices(self):
        from training.spatial_draft import sample_plan
        s,p=make_task();m=SpatialActorCritic().cuda();plan,steps=sample_plan(m,s,p)
        self.assertTrue(plan['army']);steps[-1]['reward']=1.
        from training.learner import advantages
        a,r=advantages(steps)
        self.assertEqual(r,[1.]*len(steps))
        learner=SpatialPPOLearner(m,epochs=1);update=learner.update([dict(policy_version=0,steps=steps)])
        self.assertGreater(update['parameter_delta_norm'],0)

if __name__=='__main__':unittest.main()
