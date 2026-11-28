import unittest
import torch
from training.layout_rollout import assign_rewards,terminal_score
from training.learner import advantages
from training.shared_learner import SharedPPOLearner
from training.spatial_models import SharedSpatialPolicy
from training.curriculum import make_task
from coc_battle.spatial import SpatialObserver

class EventRewardTests(unittest.TestCase):
    def test_terminal_without_speed_bonus_and_group_advantage(self):
        from training.group_relative import group_advantages
        from training.layout_exploration import evaluation_rank
        scores=[]
        for remaining in (0,1,30,60,90,120,150,180):
            outcome=dict(stars=3,destruction=100,ended=True,remaining_native=remaining)
            steps=[dict(reward=99.),dict(reward=99.)]
            assign_rewards(steps,outcome,'terminal_no_time')
            self.assertEqual([s['reward'] for s in steps],[0.,7.])
            scores.append(terminal_score(outcome,time_bonus=False))
        advantages,diagnostic=group_advantages(scores)
        self.assertEqual(advantages,[0.]*8)
        self.assertTrue(diagnostic['zero_variance'])
        a=dict(three_star_rate=1.,mean_stars=3.,mean_damage=100.,results=[dict(stars=3,remaining=180)])
        b=dict(a,results=[dict(stars=3,remaining=0)])
        self.assertEqual(evaluation_rank(a,'three_star_first_no_time'),evaluation_rank(b,'three_star_first_no_time'))

    def test_native_milestones_and_terminal_bonus(self):
        outcome=dict(stars=3,destruction=100,ended=True,remaining_native=90)
        steps=[dict(reward_progress=p,ticks=t,value=0.,terminated=False) for p,t in [(0.,8),(.49,240),(2.5,8),(4.9,800)]]
        assign_rewards(steps,outcome,'event');steps[-1]['terminated']=True
        self.assertAlmostEqual(sum(s['reward'] for s in steps),terminal_score(outcome))
        self.assertEqual(steps[0]['reward'],.49)
        self.assertAlmostEqual(steps[1]['reward'],2.01)
        self.assertAlmostEqual(steps[-1]['reward'],2.15)
        self.assertAlmostEqual(advantages(steps,gae_lambda=1)[1][0],7.05)
    def test_wait_and_nonzero_initial_progress(self):
        for progress in ([0.,0.,0.],[2.5,2.5,2.5]):
            steps=[dict(reward_progress=p) for p in progress]
            outcome=dict(stars=1,destruction=50,ended=True,remaining_native=0)
            assign_rewards(steps,outcome,'event')
            self.assertAlmostEqual(sum(s['reward'] for s in steps),2.5)
            self.assertEqual(steps[1]['reward'],0.)
    def test_actual_elapsed_gae_and_terminal_bootstrap(self):
        steps=[dict(reward=0.,value=0.,ticks=16,terminated=False),dict(reward=1.,value=0.,ticks=8,terminated=True)]
        adv,ret=advantages(steps,gae_lambda=.5,bootstrap=999)
        self.assertEqual(adv,[.25,1.]);self.assertEqual(ret,[1.,1.])
    def test_calibration_changes_only_combat_value(self):
        torch.set_num_threads(1);torch.manual_seed(17);m=SharedSpatialPolicy();l=SharedPPOLearner(m)
        s,p=make_task();obs=SpatialObserver(s,p).build(dict(step=0,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)]),dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
        a,lp,v,_=m.combat.act(obs)
        cs=[dict(observation=obs,action=a,log_prob=lp,value=v,ticks=8,reward=3.,terminated=True)]
        flags={k:p.requires_grad for k,p in m.named_parameters()}
        old={k:v.clone() for k,v in m.state_dict().items()};l.calibrate_combat_value([dict(combat=cs)])
        changed=[k for k,v in m.state_dict().items() if not torch.equal(old[k],v)]
        self.assertTrue(changed);self.assertTrue(all(k.startswith('combat.value.') for k in changed),changed)
        self.assertEqual({k:p.requires_grad for k,p in m.named_parameters()},flags)
if __name__=='__main__':unittest.main()
