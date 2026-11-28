"""Whole-policy BF16 autocast, FP32 objectives/masters, precision-safe caches."""
from copy import deepcopy
import math
import unittest
from unittest.mock import patch
import numpy as np
import torch
from training.unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
from training.unified_learner import UnifiedGRPOLearner,check_replay_consistency
from tests.test_v3_architecture import fixture
from coc_battle.v3_positions import ENCODING,tile_mask,offset_masks

class BF16Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(15)
        self.model=UnifiedV3Policy(UnifiedV3Config(encoder_layers=1,decoder_layers=1,recursive_encoder='gated'))
        self.model.compute_precision='bf16'

    def test_replay_guard_accepts_isolated_roundoff_but_rejects_broad_drift(self):
        delta=torch.zeros(32);delta[0]=.021289825439453125
        error,kl,outliers=check_replay_consistency(delta,'bf16',.2)
        self.assertAlmostEqual(error,.021289825439453125)
        self.assertLess(kl,5e-5);self.assertEqual(outliers,1)
        for bad in (torch.full((32,),.021289825439453125),torch.tensor([.1])):
            with self.assertRaisesRegex(RuntimeError,'probability mismatch'):
                check_replay_consistency(bad,'bf16',.2)
        with self.assertRaisesRegex(RuntimeError,'probability mismatch'):
            check_replay_consistency(torch.tensor([.002]),'fp32',.2)

    def test_all_frontends_fusion_decoder_heads_and_fp32_master_update(self):
        m=self.model;o=fixture();spec=o['legal_actions'][0];mask=spec['position_mask']
        cell=int(np.flatnonzero(tile_mask(mask))[0]);x=int(np.flatnonzero(offset_masks(mask,cell))[0]);y=int(np.flatnonzero(offset_masks(mask,cell,x))[0])
        action=dict(protocol=o['protocol'],position_encoding=ENCODING,choices=[dict(field=t['field'],value=t['value']) for t in spec['choices']],quantity=1,position=dict(cell=cell,offset_x=x,offset_y=y),field_active=spec['field_active'])
        modules=dict(entity=m.backbone.entity_encoder.numbers[0],resource=m.backbone.resource_encoder.numbers[0],global_=m.backbone.global_encoder.numbers[0],spatial=m.backbone.spatial_interaction.layers[0].linear1,fusion=m.backbone.encoder.layers[0].linear1,decoder=m.decoder.layers[0].linear1,choice=m.choice_head.query[0],quantity=m.quantity_head.query[0],position=m.position_head.offset_x[0])
        seen={};hooks=[module.register_forward_hook(lambda mod,args,out,name=name:seen.__setitem__(name,out.dtype)) for name,module in modules.items()]
        try:
            lp,_,ent=m.evaluate_batch([o],[action]);(-lp.mean()-.003*ent.mean()).backward()
        finally:
            for h in hooks:h.remove()
        self.assertEqual(seen,{name:torch.bfloat16 for name in modules})
        self.assertEqual(lp.dtype,torch.float32);self.assertEqual(ent.dtype,torch.float32)
        self.assertTrue(all(p.dtype==torch.float32 for p in m.parameters()))
        self.assertTrue(all(p.grad.dtype==torch.float32 and torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
        optimizer=torch.optim.Adam(m.parameters());optimizer.step()
        self.assertTrue(all(v.dtype==torch.float32 for s in optimizer.state.values() for v in s.values() if isinstance(v,torch.Tensor)))
        # BF16 cannot represent every tile index; action export must stay exact.
        high=deepcopy(o);high['legal_actions']=[deepcopy(spec)]
        high_mask=np.zeros((100,100),dtype=bool);high_mask[99,99]=True
        high['legal_actions'][0]['position_mask']=high_mask
        exported=m.act(high,greedy=True)[0]
        self.assertEqual(exported['position']['cell'],2499)

    def test_inference_caches_reuse_and_precision_invalidation(self):
        m=self.model;o=fixture();m.act(o,greedy=True)
        with patch.object(m.backbone,'spatial_compute',wraps=m.backbone.spatial_compute) as compute:
            m.act(o,greedy=True);self.assertEqual(compute.call_count,0)
            m.compute_precision='fp32';m.act(o,greedy=True);self.assertEqual(compute.call_count,1)
            m.compute_precision='bf16';m.act(o,greedy=True);self.assertEqual(compute.call_count,2)
        outputs=m.act_batch([o,o],greedy=True);lp,_,ent=m.evaluate_batch([o,o],[v[0] for v in outputs])
        self.assertLess(float((lp.detach()-torch.tensor([v[1] for v in outputs])).abs().max()),math.log1p(.02))
        self.assertTrue(torch.isfinite(ent).all())

    def test_remote_bf16_runtime_and_replay_guard(self):
        m=self.model;other=deepcopy(m);a=UnifiedGRPOLearner(m,epochs=1,devices=['cpu','cpu']);b=UnifiedGRPOLearner(other,epochs=1,devices=['cpu','cpu'],execution='processes');self.addCleanup(b.close)
        o=fixture();action,lp,_,_=m.act(o,greedy=True);eps=[dict(layout_id='same',version=0,score=float(i),steps=[dict(observation=o,action=action,log_prob=lp)]) for i in range(2)];a.normalize_groups(eps,2)
        ra=a.update(deepcopy(eps));rb=b.update(deepcopy(eps));self.assertAlmostEqual(ra['mean_weighted_loss'],rb['mean_weighted_loss'],places=5)
        for (name,p),q in zip(m.named_parameters(),other.parameters()):
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=3e-5,rtol=3e-3,msg=name)
        bad=dict(observation=o,action=action,log_prob=lp+1)
        with self.assertRaisesRegex(RuntimeError,'probability mismatch'):a._shard(m,[(bad,1.,1.)],0)
