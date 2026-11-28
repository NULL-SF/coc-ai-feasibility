import unittest,torch
from training.spatial_models import SharedSpatialPolicy
from training.curriculum import make_task
from coc_battle.spatial import SpatialObserver
from training.representation_supervision import configure_learning,decision_losses,phase_backward
class RepresentationSupervisionTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(17)
 def observation(self):
  s,p=make_task();return SpatialObserver(s,p).build(dict(step=0,destruction=0,ended=False,inventory=[dict(data=4000000,count=6,level=1)]),dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
 def test_resource_count_likelihood_and_zero_reference_kl(self):
  m=SharedSpatialPolicy();o=self.observation();head=m.combat;dist,_,h,aux=head.distributions(o);ri=1;cell,count=head.conditional(o,ri,aux);a=dict(resource=ri,count_index=0,cell=0);reference=cell.logits.detach()[None];rl,cl,kl=decision_losses(head,[o],[a],h,aux[0],reference)
  self.assertAlmostEqual(float(rl[0].detach()),-float(dist.log_prob(torch.tensor(ri)).detach()),places=5);self.assertAlmostEqual(float(cl[0].detach()),-float(count.log_prob(torch.tensor(0)).detach()),places=5);self.assertLess(float(kl[0].detach()),1e-6)
 def test_same_total_capacity_different_learning_paths(self):
  m=SharedSpatialPolicy();total=sum(p.numel() for p in m.parameters());configure_learning(m,'fusion-memory');self.assertTrue(next(m.backbone.fusion.parameters()).requires_grad);self.assertFalse(next(m.backbone.map_encoder.parameters()).requires_grad);self.assertTrue(next(m.combat.memory.parameters()).requires_grad);self.assertFalse(m.combat.cell_query.weight.requires_grad);configure_learning(m,'full-backbone');self.assertTrue(next(m.backbone.map_encoder.parameters()).requires_grad);self.assertFalse(m.combat.value.weight.requires_grad);self.assertEqual(sum(p.numel() for p in m.parameters()),total);self.assertIs(m.draft.backbone,m.combat.backbone)
 def test_recurrent_windows_reach_shared_encoder_and_keep_spatial_reference(self):
  m=SharedSpatialPolicy();configure_learning(m,'full-backbone');o=self.observation();action=dict(resource=1,count_index=0,cell=0);old=[];hidden=None
  with torch.no_grad():
   for _ in range(2):
    _,_,hidden,aux=m.combat.distributions(o,hidden);cell,_=m.combat.conditional(o,1,aux);old.append(cell.logits)
  trajectory=[dict(observation=o,action=action,reference_index=i) for i in range(2)];loss=phase_backward(m.combat,[trajectory],torch.stack(old),window_size=1)
  self.assertTrue(torch.isfinite(loss).all());self.assertLess(float(loss[2]),1e-6);gradient=next(m.backbone.map_encoder.parameters()).grad
  self.assertIsNotNone(gradient);self.assertGreater(float(gradient.norm()),0);self.assertIsNone(m.draft.resource_head[0].weight.grad);self.assertIsNone(m.combat.cell_query.weight.grad)
if __name__=='__main__':unittest.main()
