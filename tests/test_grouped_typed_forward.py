import unittest
from copy import deepcopy
import torch
from training.spatial_models import SharedSpatialPolicy
from training.recurrent_replay import recurrent_windows
from training.observation_transport import inference_observation
from test_attack_configuration_input import fixture
from coc_battle.spatial import SpatialObserver


def separate_windows(head,trajectories,window_size=16):
    hidden=head.initial_memory(len(trajectories))
    for start in range(0,max(len(t[0]) for t in trajectories),window_size):
        lengths=[min(window_size,max(0,len(t[0])-start)) for t in trajectories]
        offsets=[];observations=[]
        for (steps,_,_),length in zip(trajectories,lengths):
            offsets.append(len(observations));observations.extend(s['observation'] for s in steps[start:start+length])
        fused,maps=head.backbone.forward_batch(observations);logps=[]
        for tick in range(max(lengths)):
            active=[i for i,n in enumerate(lengths) if tick<n]
            indices=torch.tensor([offsets[i]+tick for i in active],device=head.device)
            owners=torch.tensor(active,device=head.device)
            steps=[trajectories[i][0][start+tick] for i in active]
            current,state=head.memory_step(fused[indices],hidden[owners])
            lp,_,_=head.evaluate_encoded_batch([s['observation'] for s in steps],[s['action'] for s in steps],current,maps[indices],skip_nonspatial=True)
            hidden=hidden.index_copy(0,owners,state);logps.append(lp)
        yield torch.cat(logps)
        hidden=hidden.detach()


class GroupedTypedForwardTests(unittest.TestCase):
    def test_ragged_tbptt_probabilities_and_all_gradients(self):
        torch.set_num_threads(1);torch.manual_seed(17)
        s,p=fixture();s.update(policy_input_encoding='typed-entities-v1',policy_native_positions=True,policy_position_subdivisions=2)
        observer=SpatialObserver(s,p)
        o=inference_observation(observer.build(dict(step=0,destruction=0,ended=False,inventory=[]),dict(observation_step=0,entities=[],deployment_mask=[1]*2500,deployment_mask_half=[1]*10000)))
        for memory in ['gru','causal-transformer']:
            model=SharedSpatialPolicy(architecture='hybrid',map_channels=8,residual_blocks=1,input_encoding='typed-entities-v1',native_positions=True,memory_architecture=memory,memory_context=8)
            reference=deepcopy(model);trajectories=[]
            for length in [3,19]:
                steps=[];state=None
                for _ in range(length):
                    action,lp,_,state=model.combat.act(o,state,greedy=True)
                    steps.append(dict(observation=o,action=action,log_prob=lp))
                trajectories.append((steps,[1.]*length,[0.]*length))
            for before,(_,after,_,_) in zip(separate_windows(reference.combat,trajectories),recurrent_windows(model.combat,trajectories)):
                torch.testing.assert_close(before,after,atol=3e-5,rtol=3e-5)
                before.mean().backward();after.mean().backward()
            ga=[];gb=[]
            for (name,a),(_,b) in zip(reference.named_parameters(),model.named_parameters()):
                self.assertEqual(a.grad is None,b.grad is None,name)
                if a.grad is not None:ga.append(a.grad.flatten());gb.append(b.grad.flatten())
            ga=torch.cat(ga);gb=torch.cat(gb)
            self.assertLess(float((ga-gb).norm()/ga.norm()),3e-5)
