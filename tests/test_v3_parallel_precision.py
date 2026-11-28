"""Policy-score precision inside otherwise BF16 parallel-head execution."""
import unittest
from unittest.mock import patch

import torch

from training.unified_parallel_policy import UnifiedParallelPolicy
from training.unified_v3_policy import UnifiedV3Config
from tests.test_v3_architecture import fixture
from tests.test_v3_parallel_policy import action_for
from tests.test_v3_uniform_initialization import score_outputs


class ParallelPrecisionTests(unittest.TestCase):
    def test_position_score_matmul_really_uses_fp32_and_backpropagates(self):
        torch.set_num_threads(1);torch.manual_seed(13)
        model=UnifiedParallelPolicy(UnifiedV3Config(encoder_layers=1,decoder_layers=1,
            recursive_encoder='gated',spatial_grid_size=10,attribute_encoding='typed',
            spatial_pooling='weighted',frontend_sharing='shared'),head_initialization='random-heads-v1')
        model.compute_precision='bf16';observation=fixture()
        observation['legal_actions'][0]['position_mask'][:]=True
        dtypes={}
        modules=score_outputs(model)|dict(hidden_choice=model.choice_head.row[0][0],
            hidden_quantity=model.quantity_head.query[0],hidden_position=model.position_head.query[0],
            recursive_numbers=model.backbone.shared_encoder.numbers[0],
            recursive_aggregate=model.backbone.shared_encoder.aggregate[0],
            hidden_fusion=model.backbone.encoder.layers[0].linear1,
            hidden_decoder=model.decoder.layers[0].linear1)
        hooks=[module.register_forward_hook(lambda mod,args,out,name=name:dtypes.__setitem__(name,out.dtype))
               for name,module in modules.items()]
        original=torch.bmm;seen=[]
        def traced(a,b,*args,**kwargs):
            result=original(a,b,*args,**kwargs)
            seen.append((a.dtype,b.dtype,result.dtype,result.requires_grad))
            return result
        try:
            with patch('torch.bmm',side_effect=traced):
                lp,_,entropy=model.evaluate_batch([observation],[action_for(observation,0,1)])
                (-lp.sum()-.003*entropy.sum()).backward()
        finally:
            for hook in hooks:hook.remove()
        self.assertEqual(dtypes,{name:torch.bfloat16 if name.startswith('hidden_') else torch.float32 for name in modules})
        self.assertTrue(seen)
        self.assertEqual(seen,[(torch.float32,torch.float32,torch.float32,True)]*len(seen))
        for module in (model.position_head.query,model.position_head.key):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__=='__main__':unittest.main()
