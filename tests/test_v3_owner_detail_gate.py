"""Shared owner/detail interaction without input, head or initial-policy changes."""
from copy import deepcopy
from dataclasses import replace
import unittest
import torch
from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr
from training.unified_run import build_model,parse_arguments
from training.unified_policy import policy_from_manifest
from training.unified_parallel_policy import UnifiedParallelPolicy
from tests.test_v3_architecture import fixture
from tests.test_v3_uniform_initialization import two_choices


class OwnerDetailGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def fresh(self,enabled=True):
        args=['--output','unused','--architecture','v3-parallel-object','--fusion-scene-token','--candidate-identity-residual','--attribute-record-mlp','--v2-scene-fusion']
        return build_model(parse_arguments(args+(['--owner-detail-gate'] if enabled else [])))

    def test_common_weights_and_initial_features_exact(self):
        torch.manual_seed(17);a=self.fresh(False)
        torch.manual_seed(17);b=self.fresh()
        for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
        self.assertEqual(sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters()),16512)
        with torch.no_grad():
            x=a.parallel_predictions([fixture()]);y=b.parallel_predictions([fixture()])
        torch.testing.assert_close(x['contexts'],y['contexts'],atol=0,rtol=0)
        for head in ('choice_head','quantity_head','position_head'):
            for k,v in getattr(a,head).state_dict().items():torch.testing.assert_close(v,getattr(b,head).state_dict()[k],atol=0,rtol=0)

    def test_complete_nested_details_and_owner_gate_receive_gradients(self):
        m=self.fresh();enc=m.backbone.shared_encoder
        hero=deepcopy(fixture()['typed_entities']['entities'][0])
        spell=deepcopy(fixture()['typed_entities']['resources'][0]);spell['configuration']=[hero,hero]
        x=enc.encode_typed([spell,hero])
        x[:,0].sum().backward()
        for p in (enc.owner_detail_gate.weight,enc.basic_network[0].weight,enc.record_network[0].weight,enc.detail_scale):
            self.assertIsNotNone(p.grad);self.assertGreater(p.grad.abs().max().item(),0)
        self.assertTrue(torch.isfinite(x).all())

    def test_owner_conditioning_changes_objects_but_not_anchorless_context(self):
        m=self.fresh();enc=m.backbone.shared_encoder
        roots=[fixture()['typed_entities']['entities'][0],node(kind='context',attributes=[attr('stars',1),attr('remaining_seconds',100)])]
        with torch.no_grad():
            before=enc.encode_typed(roots)
            enc.owner_detail_gate.weight.normal_(std=.05)
            after=enc.encode_typed(roots)
        self.assertGreater((before[0]-after[0]).abs().max().item(),1e-5)
        torch.testing.assert_close(before[1],after[1],atol=0,rtol=0)

    def test_uniform_heads_masks_and_trained_replay(self):
        m=self.fresh()
        with torch.no_grad():m.backbone.shared_encoder.owner_detail_gate.weight.normal_(std=.03)
        observations=[two_choices('draft'),two_choices('battle')]
        with torch.no_grad():pred=m.parallel_predictions(observations)
        torch.testing.assert_close(pred['choice'].softmax(-1),torch.full((2,2),.5),atol=0,rtol=0)
        q=pred['quantity'].softmax(-1)
        for i,n in enumerate(pred['rows']['arrays']['maximum']):
            torch.testing.assert_close(q[i,:n],torch.full((n,),1./n),atol=1e-7,rtol=1e-6)
            self.assertTrue((q[i,n:]==0).all())
        samples=[m.act_batch([o])[0] for o in observations]
        lp=m.evaluate_batch(observations,[s[0] for s in samples])[0]
        torch.testing.assert_close(lp.detach(),torch.tensor([s[1] for s in samples]),atol=1e-5,rtol=1e-6)

    def test_manifest_restore_and_guards(self):
        for enabled in (False,True):
            m=self.fresh(enabled);manifest=m.checkpoint_manifest()
            self.assertEqual('owner_detail_gate' in manifest['architecture'],enabled)
            restored=policy_from_manifest(manifest);restored.load_state_dict(m.state_dict(),strict=True)
            self.assertEqual(restored.checkpoint_manifest(),manifest)
        with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,owner_detail_gate=1))
        with self.assertRaises(ValueError):UnifiedParallelPolicy(replace(m.config,frontend_mode='generic',candidate_identity_residual=False,attribute_record_mlp=False,v2_scene_fusion=False))


if __name__=='__main__':unittest.main()
