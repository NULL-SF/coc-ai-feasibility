import copy,random,unittest
import torch
from training.curriculum import make_task
from training.spatial_draft import DraftBuilder
from training.spatial_models import SharedSpatialPolicy
from training.shared_learner import SharedPPOLearner

class RecurrentReplayTests(unittest.TestCase):
    def test_ragged_sequences_tbptt_and_joint_optimizer_updates(self):
        torch.set_num_threads(1);torch.manual_seed(17)
        base=SharedSpatialPolicy(recurrent=True);entries=[]
        for length in (3,19,35):
            s,p=make_task(budget=40);builder=DraftBuilder(s,p);steps=[];hidden=None
            for i in range(length):
                obs=builder.observation()
                ri=next(j for j,r in enumerate(obs['resources']) if r['draft_group']==('finish' if i==length-1 else 'army'))
                action=dict(resource=ri,count_index=0)
                with torch.no_grad():lp,value,_,hidden=base.draft.evaluate(obs,action,hidden)
                steps.append(dict(observation=obs,action=action,log_prob=float(lp),value=float(value),ticks=8,reward=float(length)/10 if i==length-1 else 0.,terminated=i==length-1));builder.apply(obs,action)
            # Combat and draft have independent memories. Recompute combat LPs.
            combat=[];hidden=None
            for original in steps[:max(1,length-2)]:
                step=dict(original)
                with torch.no_grad():lp,value,_,hidden=base.combat.evaluate(step['observation'],step['action'],hidden)
                step.update(log_prob=float(lp),value=float(value));combat.append(step)
            combat[-1]=dict(combat[-1],reward=2.,terminated=True)
            entries.append(dict(version=0,draft=steps,combat=combat))
        models=[];results=[]
        for vectorized in (False,True):
            model=copy.deepcopy(base);learner=SharedPPOLearner(model,epochs=2,minibatch_episodes=3,advantage_method='mc');learner.vectorized_recurrent=vectorized
            random.seed(31);results.append(learner.update(entries));models.append(model)
        a=torch.cat([p.detach().flatten() for p in models[0].parameters()]);b=torch.cat([p.detach().flatten() for p in models[1].parameters()]);initial=torch.cat([p.detach().flatten() for p in base.parameters()])
        self.assertLess(float((a-b).norm()/(a-initial).norm()),.01)
        self.assertLess(float((a-b).abs().max()),1e-4)
        self.assertLess(results[1]['initial_replay_max_abs_log_ratio'],1e-4)
        for key in ('backbone','draft','combat'):self.assertGreater(results[1]['parameter_deltas'][key],0)
        self.assertEqual(results[0]['optimizer_steps'],results[1]['optimizer_steps'])
