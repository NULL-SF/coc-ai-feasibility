"""Physical parameter sharing, optimizer ownership and both-stage feedback."""
import unittest
import torch
from training.spatial_models import SharedSpatialPolicy
from training.shared_learner import SharedPPOLearner
from training.spatial_draft import sample_plan
from training.curriculum import make_task
from coc_battle.spatial import SpatialObserver

class SharedTrainingTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(17)
    def test_one_physical_backbone_and_unique_optimizer_parameters(self):
        model=SharedSpatialPolicy();learner=SharedPPOLearner(model)
        self.assertIs(model.draft.backbone,model.combat.backbone)
        self.assertEqual(model.draft.types.weight.data_ptr(),model.combat.types.weight.data_ptr())
        ids=[id(p) for group in learner.optimizer.param_groups for p in group['params']]
        self.assertEqual(len(ids),len(set(ids)));self.assertEqual(set(ids),{id(p) for p in model.parameters()})
        counts=model.parameter_counts();self.assertEqual(counts['total'],sum(counts[k] for k in ('shared','draft_head','combat_head')))
        self.assertFalse(any('draft.backbone' in k or 'combat.backbone' in k for k in model.state_dict()))
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_joint_update_changes_both_heads_and_shared_encoder(self):
        model=SharedSpatialPolicy().cuda();learner=SharedPPOLearner(model,epochs=1,minibatch_episodes=2)
        s,p=make_task();plan,ds=sample_plan(model.draft,s,p);ds[-1]['reward']=1.
        frame=dict(step=0,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)])
        native=dict(observation_step=0,entities=[],deployment_mask=[1]*2500)
        obs=SpatialObserver(s,p).build(frame,native)
        action,lp,value,_=model.combat.act(obs)
        cs=[dict(observation=obs,action=action,log_prob=lp,value=value,ticks=8,reward=1.,terminated=True)]
        old={key:parameter.detach().clone() for key,parameter in model.named_parameters()}
        result=learner.update([dict(version=0,draft=ds,combat=cs)])
        for prefix in ('backbone.','draft.resource_head.','combat.resource_head.'):
            delta=sum(float((v-old[k]).abs().sum()) for k,v in model.named_parameters() if k.startswith(prefix))
            self.assertGreater(delta,0,prefix)
        self.assertGreater(result['parameter_delta_norm'],0)
        with self.assertRaises(ValueError):learner.update([dict(version=0,draft=ds,combat=cs)])
    def test_checkpoint_preserves_sharing_and_independent_phase_memory(self):
        model=SharedSpatialPolicy();loaded=SharedSpatialPolicy();loaded.load_state_dict(model.state_dict())
        self.assertIs(loaded.draft.backbone,loaded.combat.backbone)
        self.assertIsNot(loaded.draft.memory,loaded.combat.memory)
        self.assertIsNot(loaded.draft.value,loaded.combat.value)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(model.parameters(),loaded.parameters())))

if __name__=='__main__':unittest.main()
