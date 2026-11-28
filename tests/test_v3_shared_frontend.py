"""Shared semantic parameters, complete recursive inputs, and safe replay caches."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr
from coc_battle.unified_actions import token
from training.unified_policy import policy_from_manifest
from training.unified_transport import prepare, restore
from training.unified_v3_policy import UnifiedV3Config, UnifiedV3Policy
from training.v3_set_encoder import JsonSet, typed_json
from tests.test_v3_architecture import fixture


def shared_config(**kwargs):
    settings = dict(encoder_layers=1, decoder_layers=1, recursive_encoder='gated',
                    spatial_grid_size=10, attribute_encoding='typed',
                    spatial_pooling='weighted', frontend_sharing='shared')
    settings.update(kwargs)
    return UnifiedV3Config(**settings)


def recall_roots():
    """A deployed barbarian and a recalled hero retain different complete states."""
    barbarian = node(4000000, 'unit', attributes=[attr('hp', 100), attr('level', 13)])
    skill = node(kind='configuration', attributes=[attr('level', 10)])
    hero = node(28000001, 'unit', attributes=[attr('hp', 100), attr('level', 110),
                attr('ability_used', True)], children=[skill])
    group = node(kind='resource', attributes=[attr('remaining_count', 2)],
                 children=[hero, barbarian])
    return barbarian, hero, group


class SharedFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(23)
        self.model = UnifiedV3Policy(shared_config())
        self.encoder = self.model.backbone.shared_encoder

    def test_one_parameter_owner_and_backward_compatible_manifest(self):
        back = self.model.backbone
        for name in ('entity_encoder', 'resource_encoder', 'global_encoder'):
            self.assertIs(getattr(back, name), self.encoder)
            self.assertNotIn(name, back._modules)
        keys = list(self.model.state_dict())
        self.assertEqual(sum(k.endswith('known_symbols.weight') for k in keys), 1)
        self.assertFalse(any(k.startswith('backbone.' + name + '.') for k in keys
                             for name in ('entity_encoder', 'resource_encoder', 'global_encoder')))
        manifest = self.model.checkpoint_manifest()
        self.assertEqual(manifest['architecture']['frontend_sharing'], 'shared')
        clone = policy_from_manifest(manifest)
        clone.load_state_dict(self.model.state_dict(), strict=True)
        self.assertIs(clone.backbone.entity_encoder, clone.backbone.resource_encoder)
        self.assertEqual(clone.checkpoint_manifest(), manifest)
        roots = list(recall_roots())
        torch.testing.assert_close(clone.backbone.entity_encoder.encode_typed(roots),
                                   self.encoder.encode_typed(roots))

        old = UnifiedV3Policy(shared_config(frontend_sharing='independent'))
        old_manifest = old.checkpoint_manifest()
        self.assertNotIn('frontend_sharing', old_manifest['architecture'])
        restored = policy_from_manifest(old_manifest)
        restored.load_state_dict(old.state_dict(), strict=True)
        self.assertIsNot(restored.backbone.entity_encoder, restored.backbone.resource_encoder)
        self.assertIsNot(restored.backbone.entity_encoder, restored.backbone.global_encoder)
        with self.assertRaises(RuntimeError):
            clone.load_state_dict(old.state_dict(), strict=True)

    def test_same_known_and_unknown_fields_share_semantics_across_branches(self):
        barbarian, hero, group = recall_roots()
        raw_barbarian, raw_hero, raw_group = typed_json([barbarian, hero, group])
        hp = lambda raw: next(a for a in raw['attributes'].members if a['name'] == 'hp')
        known = [hp(raw_barbarian), hp(raw_hero), hp(raw_group['configuration'].members[0])]
        unknown = dict(known[0], name='未注册的英雄属性_⚔', value=50)
        values = known + [unknown, deepcopy(unknown)]
        outputs = [getattr(self.model.backbone, name)(values) for name in
                   ('entity_encoder', 'resource_encoder', 'global_encoder')]
        for result in outputs:
            torch.testing.assert_close(result[0], result[1])
            torch.testing.assert_close(result[0], result[2])
            torch.testing.assert_close(result[3], result[4])
            self.assertFalse(torch.allclose(result[0], result[3]))
            torch.testing.assert_close(result, outputs[0])
        self.assertIn('hp', self.encoder.symbol_ids)
        self.assertNotIn(unknown['name'], self.encoder.symbol_ids)
        loss = outputs[0][0, 0] + outputs[1][3, 1] + outputs[2][4, 2]
        loss.backward()
        hp_gradient = self.encoder.known_symbols.weight.grad[self.encoder.symbol_ids['hp']]
        self.assertGreater(float(hp_gradient.abs().sum()), 0)
        self.assertGreater(float(self.encoder.text_conv.weight.grad.abs().sum()), 0)
        self.assertTrue((self.encoder.attribute_roles.grad.abs().sum(1) > 0).all())

    def test_mixed_batch_matches_separate_outputs_and_accumulates_shared_gradients(self):
        roots = list(recall_roots())
        global_roots = [{'battle': typed_json([roots[1]])[0],
                         'control': {'phase': 'battle', 'clock': 8, 'remaining_seconds': 180}}]
        reference = deepcopy(self.encoder)
        actual = self.encoder.encode_mixed(roots, global_roots)
        expected = torch.cat((reference.encode_typed(roots), reference(global_roots)))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        weights = torch.randn_like(actual)
        (actual * weights).sum().backward()
        (expected * weights).sum().backward()
        for (name, p), q in zip(self.encoder.named_parameters(), reference.parameters()):
            if p.grad is None:
                self.assertIsNone(q.grad, name)
            else:
                self.assertIsNotNone(q.grad, name)
                torch.testing.assert_close(p.grad, q.grad, atol=1e-4, rtol=1e-3, msg=name)
        for root in roots[:2]:
            # Both independent experiences train the same hp semantic vector.
            self.encoder.zero_grad(set_to_none=True)
            self.encoder.encode_typed([root])[0, 0].backward()
            gradient = self.encoder.known_symbols.weight.grad[self.encoder.symbol_ids['hp']]
            self.assertGreater(float(gradient.abs().sum()), 0)

    def test_backbone_mixed_observation_splits_match_separate_branch_reference(self):
        observations = [deepcopy(fixture()) for _ in range(4)]
        _, _, group = recall_roots()
        observations[1]['typed_entities']['entities'] = []
        observations[1]['typed_entities']['resources'].append(group)
        observations[2]['typed_entities']['entities'] = observations[2]['typed_entities']['entities'][:1]
        observations[2]['typed_entities']['resources'] = []
        observations[3]['typed_entities']['entities'] = []
        observations[3]['typed_entities']['resources'] = []
        for i, observation in enumerate(observations):
            observation['context'] = dict(clock=8 * i, remaining_seconds=180 - 20 * i)
            observation['command_budget'] = i + 1
            observation['typed_entities']['context'] = node(kind='context', attributes=[
                attr('remaining_seconds', 180 - 20 * i), attr('stars', i)])

        reference = deepcopy(self.model.backbone)
        # Exercise the existing separate entity/resource/global call path while
        # its three accessors still refer to precisely the same shared module.
        # This avoids reusing the mixed path's concatenation/split as its oracle.
        reference.frontend_sharing = 'independent'
        self.assertIs(reference.entity_encoder, reference.resource_encoder)
        self.assertIs(reference.entity_encoder, reference.global_encoder)
        actual, valid = self.model.backbone.forward_batch(observations)
        expected, expected_valid = reference.forward_batch(observations)
        torch.testing.assert_close(valid, expected_valid)
        self.assertEqual(valid.sum(1).tolist(), [104, 103, 102, 101])
        torch.testing.assert_close(actual[valid], expected[valid], atol=3e-5, rtol=3e-5)

        # A different batch shape must not reorder global tokens or leak the
        # next observation's entities/resources into an empty branch.
        with torch.no_grad():
            for i, observation in enumerate(observations):
                single, single_valid = self.model.backbone.forward_batch([observation])
                torch.testing.assert_close(actual[i, valid[i]], single[0, single_valid[0]],
                                           atol=3e-5, rtol=3e-5)

        probe = torch.randn_like(actual)
        (actual[valid] * probe[valid]).mean().backward()
        (expected[valid] * probe[valid]).mean().backward()
        for (name, p), q in zip(self.model.backbone.named_parameters(), reference.parameters()):
            if p.grad is None:
                self.assertIsNone(q.grad, name)
            else:
                self.assertIsNotNone(q.grad, name)
                torch.testing.assert_close(p.grad, q.grad, atol=1e-4, rtol=1e-3, msg=name)

    def test_nested_recall_preserves_order_invariance_multiplicity_and_changes(self):
        barbarian, hero, group = recall_roots()
        reordered = deepcopy(group)
        reordered['configuration'].reverse()
        doubled = deepcopy(group)
        doubled['configuration'].append(deepcopy(hero))
        changed = deepcopy(group)
        changed['configuration'][0]['attributes'][0] = attr('hp', 60)
        changed_skill = deepcopy(group)
        changed_skill['configuration'][0]['configuration'][0]['attributes'][0] = attr('level', 11)
        result = self.encoder.encode_mixed([group, reordered, doubled, changed, changed_skill], [])
        torch.testing.assert_close(result[0], result[1], atol=1e-5, rtol=1e-5)
        for i in (2, 3, 4):
            self.assertFalse(torch.allclose(result[0], result[i], atol=1e-6))
        raw = typed_json([hero])[0]
        one, two = self.encoder([JsonSet((raw,)), JsonSet((raw, raw))])
        self.assertFalse(torch.allclose(one, two, atol=1e-6))
        # Group reference IDs are execution identities, not learned content.
        with patch.object(self.encoder, 'encode_typed', wraps=self.encoder.encode_typed) as encode:
            a = self.model.token_embeddings([token('group', 0, group)])
            b = self.model.token_embeddings([token('group', 99, group)])
        self.assertEqual(encode.call_count, 2)
        torch.testing.assert_close(a, b)
        a[0, 0].backward()
        self.assertGreater(float(self.encoder.aggregate[0].weight.grad.abs().sum()), 0)

    def test_mixed_inference_cache_serves_candidates_and_invalidates_on_update(self):
        roots = list(recall_roots())
        raw = [{'global_custom_field_新': {'hp': 80, 'ordered': [1, 2, 1]}}]
        with torch.no_grad():
            first = self.encoder.encode_mixed(roots, raw)
            hits = self.encoder._stats['inference_hits']
            with patch.object(self.encoder, 'forward', side_effect=AssertionError('Cached roots recomputed')):
                cached = self.encoder.encode_mixed(roots, raw)
                candidates = self.encoder.encode_typed(roots)
            self.assertGreater(self.encoder._stats['inference_hits'], hits)
            torch.testing.assert_close(first, cached)
            torch.testing.assert_close(first[:len(roots)], candidates)
            self.encoder.output.weight.add_(.1)
            updated = self.encoder.encode_mixed(roots, raw)
            self.assertFalse(torch.allclose(first, updated))
            uncached = deepcopy(self.encoder)
            uncached._inference_signature = None
            torch.testing.assert_close(updated, uncached.encode_mixed(roots, raw), atol=1e-5, rtol=1e-5)
        # Entering inference_mode then leaving it must not retain invalid tensors.
        with torch.inference_mode():
            inference = self.encoder.encode_mixed(roots, raw)
        with torch.no_grad():
            normal = self.encoder.encode_mixed(roots, raw)
        torch.testing.assert_close(inference, normal, atol=1e-5, rtol=1e-5)
        self.encoder.to('cpu')
        self.assertFalse(hasattr(self.encoder, '_feature_table'))

    def test_training_lifecycle_runs_once_and_keeps_caches_across_adam_steps(self):
        observation = fixture()
        observation['legal_actions'] = observation['legal_actions'][:1]
        packed = restore(prepare(observation, {}, wire=True), {})
        action, sampled_lp, _, _ = self.model.act(packed, greedy=True)
        reference = deepcopy(self.model)
        optimizers = [torch.optim.Adam(m.parameters(), lr=1e-5) for m in (self.model, reference)]
        with patch.object(self.encoder, 'begin_training_inputs', wraps=self.encoder.begin_training_inputs) as begin:
            self.model.begin_training_inputs()
        self.assertEqual(begin.call_count, 1)
        try:
            for epoch in range(2):
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
                actual, _, entropy = self.model.evaluate_batch([packed], [action])
                expected, _, expected_entropy = reference.evaluate_batch([packed], [action])
                if epoch == 0:
                    self.assertAlmostEqual(float(actual.detach()[0]), sampled_lp, places=4)
                torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
                (-actual.mean() - .003 * entropy.mean()).backward()
                (-expected.mean() - .003 * expected_entropy.mean()).backward()
                for (name, p), q in zip(self.model.named_parameters(), reference.parameters()):
                    if p.grad is None:
                        self.assertIsNone(q.grad, name)
                    else:
                        torch.testing.assert_close(p.grad, q.grad, atol=1e-4, rtol=1e-3, msg=name)
                self.assertGreater(float(self.encoder.known_symbols.weight.grad.abs().sum()), 0)
                self.assertGreater(float(self.model.backbone.region_score.weight.grad.abs().sum()), 0)
                for optimizer in optimizers:
                    optimizer.step()
            for (name, p), q in zip(self.model.named_parameters(), reference.parameters()):
                torch.testing.assert_close(p, q, atol=3e-6, rtol=3e-5, msg=name)
            self.assertTrue(all(not t.requires_grad and t.grad_fn is None
                                for t in self.encoder._tensor_cache.values()))
        finally:
            with patch.object(self.encoder, 'end_training_inputs', wraps=self.encoder.end_training_inputs) as end:
                stats = self.model.end_training_inputs()
            self.assertEqual(end.call_count, 1)
        self.assertIn('shared', stats)
        for name in ('entity', 'resource', 'global'):
            self.assertNotIn(name, stats)
        self.assertGreater(stats['shared']['pack_hits'], 0)
        self.assertGreater(stats['shared']['tensor_hits'], 0)
        self.assertGreater(stats['spatial']['hits'], 0)
        self.assertIsNone(self.encoder._tensor_cache)
        # The post-update inference path must match a newly loaded model.
        restored = policy_from_manifest(self.model.checkpoint_manifest())
        restored.load_state_dict(self.model.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(self.model.evaluate_batch([packed], [action])[0],
                                       restored.evaluate_batch([packed], [action])[0],
                                       atol=3e-5, rtol=3e-5)


if __name__ == '__main__':
    unittest.main()
