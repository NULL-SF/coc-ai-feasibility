import copy,pickle,random,unittest
import torch
from training.curriculum import make_task
from training.spatial_draft import DraftBuilder
from training.spatial_models import SharedSpatialPolicy
from training.shared_learner import SharedPPOLearner

class NumericReplayTests(unittest.TestCase):
    def test_phase_updates_static_draft_reuse_and_source_preservation(self):
        torch.set_num_threads(1)
        for recurrent in (False,True):
            with self.subTest(recurrent=recurrent):
                torch.manual_seed(271);base=SharedSpatialPolicy(recurrent=recurrent,public_combat_stats=True);s,p=make_task(budget=8);b=DraftBuilder(s,p);steps=[];hidden=None
                for index in range(4):
                    obs=b.observation();ri=next(i for i,r in enumerate(obs['resources']) if r['draft_group']==('finish' if index==3 else 'army'));action=dict(resource=ri,count_index=0)
                    with torch.no_grad():lp,v,_,hidden=base.draft.evaluate(obs,action,hidden)
                    steps.append(dict(observation=obs,action=action,log_prob=float(lp),value=float(v),ticks=8,reward=2. if index==3 else 0.,terminated=index==3));b.apply(obs,action)
                entries=[dict(version=0,draft=steps)];source=pickle.dumps(entries,protocol=5);models=[]
                for packed,window in ((False,64),(True,64),(True,2)):
                    m=copy.deepcopy(base);m.backbone.deduplicate_draft=not recurrent;l=SharedPPOLearner(m,epochs=2,minibatch_episodes=1,advantage_method='mc');l.numeric_replay=packed;l.vectorized_recurrent=recurrent;l.feedforward_window=window
                    random.seed(31);result=l.update(entries);models.append(m);self.assertGreater(result['parameter_deltas']['draft'],0)
                    self.assertIsNone(m.draft.resource_head[-1].bias.grad)
                    torch.testing.assert_close(m.draft.resource_head[-1].bias,base.draft.resource_head[-1].bias,atol=0,rtol=0)
                    self.assertEqual(pickle.dumps(entries,protocol=5),source)
                for x,y in zip(models[0].parameters(),models[1].parameters()):torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)
                # Chunking changes FP32 gradient accumulation order; Adam can
                # amplify tiny roundoff in near-zero-gradient coordinates.
                vector=lambda model:torch.cat([p.detach().flatten() for p in model.parameters()])
                reference=vector(models[0]);difference=vector(models[2])-reference
                self.assertLess(float(difference.abs().max()),1e-4)
                self.assertLess(float(difference.norm()/(reference-vector(base)).norm()),.01)
if __name__=='__main__':unittest.main()
