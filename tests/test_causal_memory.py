import unittest
from copy import deepcopy
import torch
from torch.nn import functional as F
from training.causal_memory import CausalTransformerMemory
from training.spatial_models import SharedSpatialPolicy
from training.recurrent_replay import recurrent_windows
from test_attack_configuration_input import fixture,observe

class CausalMemoryTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(41)

    def test_streaming_matches_full_causal_sequence(self):
        m=CausalTransformerMemory(context=32);x=torch.randn(2,11,256)
        state=None;steps=[]
        for t in range(x.shape[1]):
            h,state=m.step(x[:,t],state);steps.append(h)
        y=x
        for block in m.blocks:
            batch,length,width=y.shape;heads=block.heads;dim=width//heads
            q,k,v=block.qkv(block.norm1(y)).reshape(batch,length,3,heads,dim).unbind(2)
            def rotate(z):
                z=z.reshape(batch*length,heads,dim)
                pos=torch.arange(length).repeat(batch).to(y)
                return block.rotate(z,pos).reshape(batch,length,heads,dim).transpose(1,2)
            attention=F.scaled_dot_product_attention(rotate(q),rotate(k),v.transpose(1,2),is_causal=True,dropout_p=0.)
            y=y+block.projection(attention.transpose(1,2).reshape(batch,length,width));y=y+block.ff(block.norm2(y))
        torch.testing.assert_close(torch.stack(steps,1),m.final_norm(y),atol=2e-6,rtol=2e-6)

    def test_cache_batch_reset_window_and_gradient(self):
        m=CausalTransformerMemory(context=4);state=None;states=[None,None]
        for t in range(12):
            x=torch.randn(2,256);out,state=m.step(x,state)
            single=[]
            for i in range(2):
                h,states[i]=m.step(x[i:i+1],states[i]);single.append(h)
            torch.testing.assert_close(out,torch.cat(single),atol=2e-6,rtol=2e-6)
            if t==7:state=state.detach();states=[s.detach() for s in states]
        out.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        torch.testing.assert_close(m.step(x,None)[0],m.step(x,m.initial_state(2,x.device))[0])

    def test_policy_ragged_replay_and_common_initialization(self):
        s,p=fixture();s['policy_input_encoding']='typed-entities-v1';s['policy_native_positions']=True;s['policy_position_subdivisions']=2
        from coc_battle.spatial import SpatialObserver
        o=SpatialObserver(s,p).build(dict(step=0,destruction=0,ended=False,inventory=[]),dict(observation_step=0,entities=[],deployment_mask=[1]*2500,deployment_mask_half=[1]*10000))
        kwargs=dict(architecture='hybrid',map_channels=8,residual_blocks=1,input_encoding='typed-entities-v1',native_positions=True)
        torch.manual_seed(17);gru=SharedSpatialPolicy(**kwargs)
        torch.manual_seed(17);m=SharedSpatialPolicy(**kwargs,memory_architecture='causal-transformer',memory_context=8)
        for name,value in gru.state_dict().items():
            if not name.startswith('combat.memory.'):torch.testing.assert_close(value,m.state_dict()[name],atol=0,rtol=0)
        trajectories=[]
        for length in (3,19):
            steps=[];state=None
            for t in range(length):
                a,lp,v,state=m.combat.act(o,state,greedy=True)
                steps.append(dict(observation=o,action=a,log_prob=lp))
            trajectories.append((steps,[1.]*length,[0.]*length))
        for records,lp,v,ent in recurrent_windows(m.combat,trajectories,window_size=16):
            torch.testing.assert_close(lp,lp.new_tensor([r[0]['log_prob'] for r in records]),atol=3e-5,rtol=0)
            (-lp.mean()).backward()
        self.assertGreater(m.combat.memory.blocks[0].qkv.weight.grad.abs().sum().item(),0)
        clone=deepcopy(m);clone.load_state_dict(m.state_dict())
        self.assertEqual(m.combat.act(o,greedy=True)[0],clone.combat.act(o,greedy=True)[0])

if __name__=='__main__':unittest.main()
