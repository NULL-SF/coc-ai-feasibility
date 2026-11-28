"""Joint scene/candidate frontend equals separate encodings and keeps inputs whole."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr
from training.unified_v3_policy import UnifiedV3Config
from training.v3_backbone import V3Backbone
from tests.test_v3_architecture import fixture
from tests.test_v3_scene_assembly import inputs as scene_inputs


def make_backbone(sharing='shared'):
    return V3Backbone(UnifiedV3Config(encoder_layers=1, decoder_layers=1,
        recursive_encoder='gated', attribute_encoding='typed',
        frontend_sharing=sharing, spatial_grid_size=10, spatial_pooling='weighted'))


def complete_roots():
    definition = node(4000000, 'configuration', attributes=[attr('level', 12)])
    wrapper = node(4000000, 'resource', attributes=[attr('remaining_count', 3)], children=[definition])
    other_wrapper = node(4000000, 'resource', attributes=[attr('remaining_count', 9)], children=[definition])
    unknown = dict(attr('hp', 42), key='召回自定义字段_⚔')
    skill = node(kind='configuration', attributes=[attr('level', 2), unknown])
    hero = node(28000001, 'unit', attributes=[attr('hp', 123), attr('ability_used', True)], children=[skill])
    group = node(kind='resource', attributes=[attr('remaining_count', 2)], children=[hero, definition])
    changed = deepcopy(group)
    changed['configuration'][0]['configuration'][0]['attributes'][1]['raw_value'] = 142
    # The two wrappers share the exact definition but have different states;
    # the same wrapper occurs twice and must keep both output/gradient slots.
    return [wrapper, deepcopy(wrapper), other_wrapper, group, changed, definition]


def scene_batch(roots):
    result = [deepcopy(fixture()) for _ in range(4)]
    result[0]['typed_entities']['resources'].extend([roots[0], roots[3]])
    result[1]['typed_entities']['entities'] = []
    result[2]['typed_entities']['resources'] = []
    result[3]['typed_entities']['entities'] = []
    result[3]['typed_entities']['resources'] = []
    for i, observation in enumerate(result):
        observation['context'] = dict(clock=8 * i, remaining_seconds=180 - i)
    return result


def separate(backbone, observations, candidates):
    memory, valid = backbone.forward_batch(observations)
    return memory, valid, backbone.resource_encoder.encode_typed(candidates)


class JointFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(71)

    def assert_gradients_equal(self, actual, reference):
        for (name, parameter), other in zip(actual.named_parameters(), reference.parameters()):
            if parameter.grad is None:
                self.assertIsNone(other.grad, name)
            else:
                self.assertIsNotNone(other.grad, name)
                torch.testing.assert_close(parameter.grad, other.grad, atol=1e-4, rtol=1e-3, msg=name)

    def test_whole_wrappers_repeated_roots_and_scene_outputs_match_separate(self):
        roots = complete_roots()
        observations = scene_batch(roots)
        for sharing in ('independent', 'shared'):
            with self.subTest(sharing=sharing):
                actual = make_backbone(sharing)
                reference = deepcopy(actual)
                with patch.object(actual.entity_encoder, 'encode_mixed',
                                  wraps=actual.entity_encoder.encode_mixed) as mixed:
                    memory, valid, candidates = actual.forward_with_candidates(observations, roots)
                if sharing == 'shared':
                    self.assertEqual(mixed.call_count, 1)
                    passed_roots, globals_ = mixed.call_args.args
                    self.assertEqual([id(r) for r in passed_roots[-len(roots):]], [id(r) for r in roots])
                    self.assertEqual(len(globals_), len(observations))
                else:
                    self.assertEqual(mixed.call_count, 0)
                expected, expected_valid, expected_candidates = separate(reference, observations, roots)
                torch.testing.assert_close(valid, expected_valid)
                torch.testing.assert_close(memory, expected, atol=3e-5, rtol=3e-5)
                torch.testing.assert_close(candidates, expected_candidates, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(candidates[0], candidates[1], atol=2e-5, rtol=2e-5)
                self.assertFalse(torch.allclose(candidates[0], candidates[2]))
                self.assertFalse(torch.allclose(candidates[3], candidates[4]))
                memory_probe = torch.randn_like(memory)
                candidate_probe = torch.randn_like(candidates)
                ((memory[valid] * memory_probe[valid]).mean() + (candidates * candidate_probe).mean()).backward()
                ((expected[valid] * memory_probe[valid]).mean() + (expected_candidates * candidate_probe).mean()).backward()
                self.assert_gradients_equal(actual, reference)
                self.assertGreater(float(actual.resource_encoder.known_symbols.weight.grad.abs().sum()), 0)
                self.assertGreater(float(actual.resource_encoder.text_conv.weight.grad.abs().sum()), 0)

    def test_empty_candidates_preserve_public_forward_and_parameter_state(self):
        observations = [fixture()]
        for sharing in ('independent', 'shared'):
            with self.subTest(sharing=sharing):
                back = make_backbone(sharing)
                parameter_shapes = [(name, tuple(p.shape)) for name, p in back.named_parameters()]
                state_keys = list(back.state_dict())
                a, av = back.forward_batch(observations)
                b, bv, candidates = back.forward_with_candidates(observations, [])
                torch.testing.assert_close(a, b)
                torch.testing.assert_close(av, bv)
                self.assertEqual(candidates.shape, (0, 128))
                self.assertEqual(list(back.state_dict()), state_keys)
                self.assertEqual([(name, tuple(p.shape)) for name, p in back.named_parameters()], parameter_shapes)
                clone = make_backbone(sharing)
                clone.load_state_dict(back.state_dict(), strict=True)
                with self.assertRaisesRegex(ValueError, 'Empty scene'):
                    back.forward_with_candidates([], complete_roots())

    def test_cache_hits_skip_scene_indices_and_fixed_grid_position(self):
        back = make_backbone()
        back.begin_training_inputs()
        try:
            esizes, rsizes = [2, 0], [0, 3]
            values = scene_inputs(10, esizes, rsizes, random=True)
            expected = back.assemble_scene(*values, esizes, rsizes)
            # These builders belong only to immutable input layout metadata.
            with patch('training.v3_backbone.np.arange', side_effect=AssertionError('Rebuilt scene indices')):
                actual = back.assemble_scene(*values, esizes, rsizes)
            torch.testing.assert_close(actual[0], expected[0])
            torch.testing.assert_close(actual[1], expected[1])
            observations = [fixture()]
            roots = complete_roots()
            first = back.forward_with_candidates(observations, roots)
            with patch('training.v3_backbone.sinusoidal', side_effect=AssertionError('Rebuilt fixed position')):
                second = back.forward_with_candidates(observations, roots)
            for a, b in zip(first, second):
                torch.testing.assert_close(a, b)
            self.assertTrue(all(not value.requires_grad and value.grad_fn is None
                                for value in back.entity_encoder._tensor_cache.values()))
        finally:
            stats = back.end_training_inputs()
        self.assertGreater(stats['shared']['tensor_hits'], 0)

    def test_training_cache_across_updates_and_inference_dtype_lifecycle(self):
        roots = complete_roots()
        observations = [fixture()]
        actual = make_backbone()
        reference = deepcopy(actual)
        optimizers = [torch.optim.SGD(model.parameters(), lr=1e-3) for model in (actual, reference)]
        actual.begin_training_inputs()
        reference.begin_training_inputs()
        try:
            # Warm caches in inference_mode first; cached metadata must remain
            # safe when later autograd saves indices/masks for backward.
            with torch.inference_mode():
                actual.forward_with_candidates(observations, roots)
            for _ in range(2):
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
                a, valid, ac = actual.forward_with_candidates(observations, roots)
                b, bv, bc = separate(reference, observations, roots)
                torch.testing.assert_close(valid, bv)
                torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
                torch.testing.assert_close(ac, bc, atol=2e-5, rtol=2e-5)
                probe, cp = torch.randn_like(a), torch.randn_like(ac)
                ((a[valid] * probe[valid]).mean() + (ac * cp).mean()).backward()
                ((b[bv] * probe[bv]).mean() + (bc * cp).mean()).backward()
                self.assert_gradients_equal(actual, reference)
                for optimizer in optimizers:
                    optimizer.step()
            with torch.no_grad():
                for a, b in zip(actual.forward_with_candidates(observations, roots),
                                separate(reference, observations, roots)):
                    torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
            self.assertTrue(all(not value.requires_grad and value.grad_fn is None
                                for value in actual.entity_encoder._tensor_cache.values()))
        finally:
            actual.end_training_inputs()
            reference.end_training_inputs()
        actual.double()
        self.assertIsNone(actual.entity_encoder._tensor_cache)
        actual.begin_training_inputs()
        try:
            values = actual.forward_with_candidates(observations, roots)
            self.assertEqual(values[0].dtype, torch.float64)
            self.assertEqual(values[2].dtype, torch.float64)
            (values[0][values[1]].square().mean() + values[2].square().mean()).backward()
            self.assertTrue(torch.isfinite(actual.source.weight.grad).all())
        finally:
            actual.end_training_inputs()


if __name__ == '__main__':
    unittest.main()
