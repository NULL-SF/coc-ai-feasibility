"""Contract regressions for the new unified actor, input and native adapter masks."""
from copy import deepcopy
import io
import unittest
import numpy as np
import torch
from coc_battle.unified_actions import PROTOCOL,OPERATIONS,leaf,token,resolve,candidates
from coc_battle.unified_draft import UnifiedDraft
from training.unified_policy import UnifiedAttackPolicy,UnifiedPolicyConfig
from training.unified_learner import UnifiedGRPOLearner
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.verify_unified_native import choose


class UnifiedAttackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);torch.manual_seed(19)
        cls.scenario,_=make_task();cls.profile=permanent_attack_profile(18)

    def draft(self,th=18):return UnifiedDraft(self.scenario,permanent_attack_profile(th))

    def test_all_townhalls_have_exact_owned_candidates_and_hero_caps(self):
        for th in range(1,19):
            d=self.draft(th);p=d.builder.profile;o=d.observation()
            offered={t['value'] for x in o['legal_actions'] for t in x['choices'] if t['field']=='resource'}
            from training.spatial_draft import _key
            expected={r['type_id'] for g in ('army','spells','reinforcements') for r in p[g] if r.get('available_count')!=0 and p['capacities'][_key(g,r)[0]]>=_key(g,r)[1]}
            self.assertEqual(offered,expected)
            for hero in p['heroes'][:p['capacities']['hero_slots']]:
                o=d.observation();d.apply(o,choose(o,'select_hero',hero=hero['type_id']))
            self.assertFalse(any(x['choices'][0]['value']=='select_hero' for x in d.observation()['legal_actions']))

    def test_early_start_no_forced_full_army_no_gear_requirement(self):
        d=self.draft();o=d.observation();self.assertFalse(any(x['choices'][0]['value']=='start_attack' for x in o['legal_actions']))
        d.apply(o,choose(o,'select_hero',hero=28000001));o=d.observation()
        self.assertTrue(any(x['choices'][0]['value']=='add_troop' for x in o['legal_actions']))
        d.apply(o,choose(o,'start_attack'));self.assertEqual(d.plan()['army'],[])
        self.assertEqual(d.plan()['equipment'][0]['item_type_ids'],[])
        with self.assertRaises(ValueError):d.apply(o,choose(o,'start_attack'))

    def test_pet_equipment_interleave_unique_owners_and_optional(self):
        d=self.draft()
        for h in (28000000,28000001):
            o=d.observation();d.apply(o,choose(o,'select_hero',hero=h))
        o=d.observation();pet=d.builder.profile['pets'][0]['type_id'];other=d.builder.profile['pets'][1]['type_id']
        d.apply(o,choose(o,'set_pet',pet=pet,hero=28000001));o=d.observation()
        self.assertFalse(any(any(t['field']=='pet' and t['value']==pet for t in x['choices']) for x in o['legal_actions']))
        self.assertFalse(any(x['choices'][0]['value']=='set_pet' and any(t['field']=='hero' and t['value']==28000001 for t in x['choices']) for x in o['legal_actions']))
        d.apply(o,choose(o,'set_pet',pet=other,hero=28000000));o=d.observation()
        # Configuration owner is present in the hero's typed children.
        resources=o['typed_entities']['resources'];queen=next(n for n in resources if n['type_id']==28000001)
        self.assertTrue(any(c['type_id']==pet for c in queen['configuration']))
        gear=d.builder.compatible[28000001][0];d.apply(o,choose(o,'set_equipment',equipment=gear,hero=28000001))
        self.assertTrue(any(x['choices'][0]['value']=='add_troop' for x in d.observation()['legal_actions']))

    def test_one_siege_shared_sources_and_two_super_types(self):
        d=self.draft();o=d.observation();d.apply(o,choose(o,'add_siege'))
        self.assertFalse(any(x['choices'][0]['value']=='add_siege' for x in d.observation()['legal_actions']))
        from offense_options import super_rules
        supers=[r['type_id'] for r in d.builder.profile['army'] if r['type_id'] in super_rules()]
        for ident in supers[:2]:
            o=d.observation();d.apply(o,choose(o,'add_troop',source='army',resource=ident))
        o=d.observation()
        self.assertFalse(any(x['choices'][0]['value']=='add_troop' and x['execution']['group']=='army' and x['execution']['type_id'] in supers[2:] for x in o['legal_actions']))
        # Donation supers don't use the own licence budget.
        self.assertTrue(any(x['choices'][0]['value']=='add_troop' and x['execution']['group']=='reinforcements' and x['execution']['type_id'] in supers for x in o['legal_actions']))

    def test_unbounded_integer_draft_quantity_and_revalidation(self):
        d=self.draft();o=d.observation();a=choose(o,'add_troop',resource=4000000,source='army',quantity=37)
        d.apply(o,a);self.assertEqual(d.builder.selected['army'][4000000],37)
        with self.assertRaises(ValueError):d.apply(o,a)
        o=d.observation();a=choose(o,'add_troop',resource=4000000,source='army',quantity=10000)
        with self.assertRaises(ValueError):d.apply(o,a)

    def battle_fixture(self):
        d=self.draft();o=d.observation();o=dict(o,phase='battle',command_budget=3,context=dict(clock=8,remaining_seconds=210,preparation=True))
        rep=next(t['node'] for x in o['legal_actions'] for t in x['choices'] if t['field']=='resource')
        mask=np.zeros((100,100),bool);mask[0,:3]=True
        o['legal_actions']=[leaf('deploy_troop',[token('source','army'),token('resource',4000000,rep)],maximum=3,quantity=True,spatial=True,position_mask=mask,data=4000000,resource_key='troop:army:4000000'),leaf('wait',maximum=8,quantity=True)]
        return o

    def test_wait_one_and_no_manual_end(self):
        o=self.battle_fixture();resolve(o,choose(o,'wait',quantity=1))
        self.assertNotIn('end_attack',OPERATIONS)
        with self.assertRaises(ValueError):resolve(o,choose(o,'wait',quantity=9))

    def test_battle_action_uses_one_normal_tick_and_one_feedback(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from coc_battle.unified_battle import UnifiedBattle
        env=SimpleNamespace(frame=dict(step=8,ended=False));calls=[]
        env.env=SimpleNamespace(level=0,integer=lambda _:env.frame['step'])
        def advance(ticks,actions,**kwargs):
            calls.append((ticks,actions));env.frame['step']+=ticks
            return dict(commands=[dict(result=0,kind=a['kind']) for a in actions])
        env.advance=advance;env.execute_commands=Mock(side_effect=AssertionError('No immediate feedback allowed'))
        b=UnifiedBattle.__new__(UnifiedBattle);b.env=env;b.revision=0;b.observer=SimpleNamespace(record=Mock())
        o=self.battle_fixture();o['revision']=0
        r=b.apply(o,choose(o,'deploy_troop',quantity=3,position=(0,0)))
        self.assertEqual((r['ticks'],r['submitted'],env.frame['step']),(1,3,9))
        self.assertEqual(len(calls),1);self.assertEqual(calls[0][0],1)
        self.assertEqual(len(calls[0][1]),3);self.assertTrue(all(a==calls[0][1][0] for a in calls[0][1]))
        with self.assertRaises(ValueError):b.apply(o,choose(o,'deploy_troop'))
        o=dict(o,revision=1,context=dict(clock=9))
        r=b.apply(o,choose(o,'wait',quantity=8))
        self.assertEqual((r['ticks'],r['submitted'],env.frame['step']),(8,0,17))
        self.assertEqual(calls[-1],(8,[]));env.execute_commands.assert_not_called()

    def test_eight_tick_actions_and_exponential_wait(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from coc_battle.unified_battle import UnifiedBattle
        env=SimpleNamespace(frame=dict(step=8,ended=False),initial_scenario=dict(max_steps=16000))
        env.env=SimpleNamespace(level=0,integer=lambda _:env.frame['step'])
        calls=[]
        def advance(ticks,actions,**kwargs):
            calls.append((ticks,actions));env.frame['step']+=ticks
            return dict(commands=[dict(result=0,kind=a['kind']) for a in actions])
        env.advance=advance
        b=UnifiedBattle.__new__(UnifiedBattle);b.env=env;b.tick_unit=8;b.revision=0;b.observer=SimpleNamespace(record=Mock())
        o=self.battle_fixture();o['revision']=0
        r=b.apply(o,choose(o,'deploy_troop',quantity=3,position=(0,0)))
        self.assertEqual((r['ticks'],r['submitted'],env.frame['step']),(8,3,16))
        self.assertEqual(len(calls),1)
        for index,duration in enumerate([8,16,32,64,128,256,512,1024,2048],1):
            o=dict(o,revision=b.revision,context=dict(clock=env.frame['step']),legal_actions=[leaf('wait',maximum=9,quantity=True,wait_durations=[8*2**i for i in range(9)])])
            r=b.apply(o,choose(o,'wait',quantity=index))
            self.assertEqual(r['ticks'],duration)
            self.assertEqual(r['submitted'],0)

    def test_three_heads_exact_replay_gradients_and_dummy_fields(self):
        m=UnifiedAttackPolicy(UnifiedPolicyConfig(encoder_layers=1,decoder_layers=1))
        self.assertEqual(m.backbone.typed_encoder.width,128)
        self.assertFalse(hasattr(m,'draft'));self.assertFalse(hasattr(m,'combat'));self.assertFalse(hasattr(m,'value'))
        o=self.battle_fixture()
        a=choose(o,'deploy_troop',quantity=2,position=(0,0))
        lp,_,ent=m.evaluate_batch([o],[a]);self.assertTrue(torch.isfinite(ent).all())
        (-lp.mean()).backward()
        for head in (m.choice_head,m.quantity_head,m.position_head):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in head.parameters() if p.grad is not None),0)
        m.zero_grad(set_to_none=True)
        d=self.draft();od=d.observation();ad,old,_,_=m.act(od)
        actual=m.evaluate_batch([od],[ad])[0];self.assertAlmostEqual(float(actual.detach()),old,places=6)
        changed=deepcopy(ad);changed['position']=dict(cell=-999,offset_x=-22,offset_y=99999)
        self.assertEqual(float(m.evaluate_batch([od],[changed])[0].detach()),old)
        (-actual.mean()).backward();self.assertTrue(all(p.grad is None or p.grad.count_nonzero()==0 for p in m.position_head.parameters()))
        ab,old,_,_=m.act(o);self.assertAlmostEqual(float(m.evaluate_batch([o],[ab])[0].detach()),old,places=6)

    def test_partial_account_and_default_mode_do_not_inherit_old_plan(self):
        from coc_battle.profiles import validate_attack_options
        from coc_battle.army_plan import compile_army_plan
        p=deepcopy(self.profile);p['army']=[];p['spells']=[];p['reinforcements']=[];p['equipment']=[];p['pets']=[]
        p['heroes']=[h for h in p['heroes'] if h['type_id']==28000002];p['capacities']['army_housing']=0
        p=validate_attack_options(p);d=UnifiedDraft(self.scenario,p);o=d.observation()
        d.apply(o,choose(o,'select_hero',hero=28000002));o=d.observation();d.apply(o,choose(o,'start_attack'))
        scenario=deepcopy(self.scenario);scenario.setdefault('attacker',{})['hero_modes']=[dict(id=28000002,cnt=1)]
        compiled=compile_army_plan(scenario,p,d.plan())
        self.assertEqual(compiled['attacker']['hero_modes'],[dict(id=28000002,cnt=0)])
        self.assertEqual(compiled['attacker']['character_item_equipped_characters'],[])

    def test_synchronous_replica_gradient_matches_single_device(self):
        m=UnifiedAttackPolicy(UnifiedPolicyConfig(encoder_layers=1,decoder_layers=1));replicated=deepcopy(m)
        one=UnifiedGRPOLearner(m,epochs=1);two=UnifiedGRPOLearner(replicated,epochs=1,devices=['cpu','cpu'])
        o=self.draft().observation();episodes=[]
        for score in (0.,3.):
            a,p,_,_=m.act(o);episodes.append(dict(layout_id='same',version=0,score=score,steps=[dict(observation=o,action=a,log_prob=p)]))
        one.normalize_groups(episodes,2);one.update(episodes);two.update(episodes)
        for p,q in zip(m.parameters(),replicated.parameters()):torch.testing.assert_close(p,q,atol=1e-6,rtol=1e-4)

    def test_checkpoint_ownership_and_learning_update(self):
        m=UnifiedAttackPolicy(UnifiedPolicyConfig(encoder_layers=1,decoder_layers=1));learner=UnifiedGRPOLearner(m,epochs=1)
        o=self.draft().observation();episodes=[]
        for score in (0.,3.):
            a,p,_,_=m.act(o);episodes.append(dict(layout_id='same',version=0,score=score,steps=[dict(observation=o,action=a,log_prob=p)]))
        learner.normalize_groups(episodes,2);before=m.choice_head.query[0].weight.detach().clone();r=learner.update(episodes)
        self.assertLess(r['initial_replay_error'],1e-5);self.assertGreater(float((before-m.choice_head.query[0].weight.detach()).abs().sum()),0)
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path=directory+'/model.pt';learner.save(path);learner.load(path);self.assertEqual(learner.version,1);self.assertEqual(learner.total_optimizer_steps,1)
            bad=torch.load(path,weights_only=False);bad['manifest']['protocol']['protocol']='legacy';torch.save(bad,path)
            with self.assertRaises(ValueError):learner.load(path)


if __name__=='__main__':unittest.main()
