import unittest
import torch
from training.curriculum import make_task
from training.spatial_draft import DraftBuilder
from training.spatial_models import SharedSpatialPolicy
from training.attack_imitation import action_components,imitation_windows

class ImitationTests(unittest.TestCase):
    def test_components_match_policy_likelihood_and_gradients_reach_backbone(self):
        torch.set_num_threads(1);torch.manual_seed(123)
        s,p=make_task(budget=8);o=DraftBuilder(s,p).observation();m=SharedSpatialPolicy()
        outputs=m.combat.act_batch([o,o],greedy=True);actions=[x[0] for x in outputs]
        fused,maps=m.backbone.forward_batch([o,o]);h=m.combat.memory(fused,torch.zeros(2,256))
        part=action_components(m.combat,[o,o],actions,h,maps)
        expected=m.combat.evaluate_encoded_batch([o,o],actions,h,maps)[0]
        actual=part['resource_logp']+part['count_logp']+part['cell_logp']
        torch.testing.assert_close(actual,expected)
        (-actual.mean()).backward();self.assertIsNotNone(m.backbone.map_encoder[0].weight.grad)
    def test_ragged_recurrence_preserves_step_count_and_windows(self):
        torch.set_num_threads(1);s,p=make_task(budget=8);o=DraftBuilder(s,p).observation();m=SharedSpatialPolicy()
        a=m.combat.act(o)[0];trajectories=[[dict(observation=o,action=a)]*n for n in [3,1]]
        windows=list(imitation_windows(m.combat,trajectories,window_size=2))
        self.assertEqual(sum(len(w['kinds']) for w in windows),4)
        self.assertEqual(len(windows),2)

class RotatedReferenceTests(unittest.TestCase):
    def test_rotated_legal_mask_maps_back_to_original_cell(self):
        import numpy as np
        from types import SimpleNamespace
        from tools.explore_tactical_control import RotatedTemplate
        mask=np.zeros((48,48),dtype=bool);mask[7,13]=True
        obs=dict(entities=[dict(position=[13.5,7.5])],resources=[dict(spatial=True,position_mask=mask)])
        for k in range(4):
            actor=RotatedTemplate(SimpleNamespace(device=torch.device('cpu')),k)
            actor.base=SimpleNamespace(act_batch=lambda observations,*args,**kwargs:[(dict(resource=0,count_index=0,cell=int(np.flatnonzero(o['resources'][0]['position_mask'])[0])),0.,0.,None) for o in observations])
            self.assertEqual(actor.act_batch([obs])[0][0]['cell'],7*48+13)

class WaitGateTests(unittest.TestCase):
    def test_zero_gate_preserves_policy_and_training_replay(self):
        from copy import deepcopy
        torch.set_num_threads(1);torch.manual_seed(31)
        s,p=make_task(budget=8);o=DraftBuilder(s,p).observation()
        # The draft observer has no battle resources; use its legal candidate
        # list exactly as the existing combat replay tests do.
        base=SharedSpatialPolicy();gated=SharedSpatialPolicy(wait_gate=True)
        missing=gated.load_state_dict(base.state_dict(),strict=False)
        self.assertTrue(all(k.startswith('combat.wait_gate.') for k in missing.missing_keys))
        x=base.combat.act_batch([o,o],greedy=True);y=gated.combat.act_batch([o,o],greedy=True)
        for a,b in zip(x,y):
            self.assertEqual(a[0],b[0]);self.assertAlmostEqual(a[1],b[1],places=6)
        # Explicit synthetic WAIT/active masks isolate the state-only gate.
        o=deepcopy(o);o['resources'][0]['kind']='wait'
        with torch.no_grad():gated.combat.wait_gate[-1].bias.fill_(1.)
        action=gated.combat.act_batch([o],greedy=True)[0]
        replay=gated.combat.evaluate(o,action[0])
        self.assertAlmostEqual(action[1],float(replay[0].detach()),places=5)
        (-replay[0]).backward();self.assertIsNotNone(gated.combat.wait_gate[-1].bias.grad)
