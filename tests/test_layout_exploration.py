import unittest
import torch
from training.layout_rollout import terminal_score
from training.learner import advantages
from training.spatial_models import SharedSpatialPolicy
from training.curriculum import make_task
from training.spatial_draft import DraftBuilder


class LayoutExplorationTests(unittest.TestCase):
    def test_model_selection_can_prioritize_three_star_reliability(self):
        from training.layout_exploration import evaluation_rank,evaluation_progress
        a=dict(three_star_rate=.6,mean_stars=1.8,mean_damage=70,results=[dict(stars=3,remaining=40)])
        b=dict(three_star_rate=.5,mean_stars=2.4,mean_damage=90,results=[dict(stars=3,remaining=80)])
        self.assertGreater(evaluation_rank(a),evaluation_rank(b))
        self.assertGreater(evaluation_rank(b,'native_lexicographic'),evaluation_rank(a,'native_lexicographic'))
        self.assertEqual(evaluation_progress(dict(a,mean_score=4.3),'three_star_first'),.6)
        self.assertEqual(evaluation_progress(dict(a,mean_score=4.3),'native_lexicographic'),4.3)

    def test_generated_attack_profiles_use_townhall_maximum_levels(self):
        from training.layout_tasks import attack_profile,task_from_record
        from full_configuration import choices
        for th in range(1,19):
            profile=attack_profile(th,17)
            self.assertEqual(profile,attack_profile(th,9871))
            options=choices(th)
            for group in ('army','spells','heroes'):
                self.assertEqual({r['type_id']:r['level'] for r in profile[group]},
                                 {r['data']:r['level'] for r in options[group]})
            gear={r['data']:r['level'] for hero in options['heroes'] for r in hero['equipment']}
            self.assertEqual({r['type_id']:r['level'] for r in profile['equipment']},gear)
        scenario={'layout':{'buildings':[{'lvl':1}]}}
        actual,profile=task_from_record(dict(scenario=scenario,entry=dict(townhall=12),profile={'old':True}),2)
        self.assertEqual(actual,scenario)
        self.assertIsNot(actual,scenario)
        self.assertEqual(profile,attack_profile(12))

    def test_validation_selection_never_repeats_small_townhall_groups(self):
        from training.layout_tasks import select_cases
        records=[dict(entry=dict(id=str(i),townhall=th),split='validation') for i,th in enumerate([1,2,2,2,3,3])]
        catalog=dict(eligible=records)
        for count in (3,5,6,10):
            chosen=select_cases(catalog,'validation',count)
            self.assertEqual(len(chosen),min(count,6))
            self.assertEqual(len({r['entry']['id'] for r in chosen}),len(chosen))
        self.assertEqual(select_cases(catalog,'validation',6),records)

    def test_terminal_order(self):
        def r(s,d,t=0):return terminal_score(dict(stars=s,destruction=d,remaining_native=t,ended=True))
        self.assertGreater(r(2,50),r(1,99));self.assertGreater(r(1,70),r(1,69))
        self.assertGreater(r(3,100,100),r(3,100,99));self.assertEqual(r(2,99,100),r(2,99,0))
        with self.assertRaises(ValueError):r(3,99)

    def test_mc_reward_reaches_early_actions_without_tick_decay(self):
        steps=[dict(reward=0.,value=.3,ticks=240,terminated=False) for _ in range(1000)]
        steps[-1].update(reward=5.,terminated=True)
        adv,ret=advantages(steps,gae_lambda=1.)
        self.assertTrue(all(abs(a-4.7)<1e-9 for a in adv));self.assertTrue(all(r==5 for r in ret))

    def test_memory_free_model_shares_backbone_and_ignores_history(self):
        torch.set_num_threads(1);model=SharedSpatialPolicy(recurrent=False)
        s,p=make_task();obs=DraftBuilder(s,p).observation()
        with torch.no_grad():
            a,_,va=model.draft.encode(obs,None);b,_,vb=model.draft.encode(obs,torch.randn(1,256))
        self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(va,vb))
        self.assertIs(model.draft.backbone,model.combat.backbone)

if __name__=='__main__':unittest.main()
