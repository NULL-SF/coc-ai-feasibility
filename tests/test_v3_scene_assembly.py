"""Batched scene assembly preserves the former per-scene values and gradients."""
from copy import deepcopy
import math
import unittest
from unittest.mock import patch

import torch
from torch.nn.utils.rnn import pad_sequence

from training.unified_policy import policy_from_manifest
from training.unified_v3_policy import UnifiedV3Config, UnifiedV3Policy
from training.v3_backbone import V3Backbone
from tests.test_v3_architecture import fixture


def config(grid=10, sharing='shared'):
    return UnifiedV3Config(encoder_layers=1, decoder_layers=1,
                           recursive_encoder='gated', spatial_grid_size=grid,
                           attribute_encoding='typed', frontend_sharing=sharing)


def legacy_assembly(source, spatial, entities, resources, globals_, esizes, rsizes):
    """The original forward_batch assembly, kept independent of new indices."""
    echunks, rchunks = torch.split(entities, esizes), torch.split(resources, rsizes)
    roots = [torch.cat((spatial[i] + source[0], echunks[i] + source[1],
                       rchunks[i] + source[2], globals_[i:i + 1] + source[3]), 0)
             for i in range(len(esizes))]
    lengths = torch.tensor([len(root) for root in roots], device=source.device)
    padded = pad_sequence(roots, batch_first=True)
    valid = torch.arange(padded.shape[1], device=source.device)[None] < lengths[:, None]
    return padded, valid


def inputs(grid, esizes, rsizes, dtypes=None, *, random=False):
    dtypes = dtypes or (torch.float32,) * 4
    shapes = [(len(esizes), grid * grid, 128), (sum(esizes), 128),
              (sum(rsizes), 128), (len(esizes), 128)]
    result = []
    for branch, (shape, dtype) in enumerate(zip(shapes, dtypes)):
        if random:
            value = torch.randn(shape, dtype=dtype)
        else:
            # Distinct positions, observations, and branches expose reordering.
            value = (torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape)
                     / 128 + 10000 * branch).to(dtype)
        result.append(value)
    return result


class SceneAssemblyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(51)

    def test_order_padding_and_masks_for_empty_and_unequal_scenes(self):
        # First two patterns have equal batch size/totals/max length but
        # different boundaries, so a cache keyed only by shape would be wrong.
        patterns = [([3, 0, 1, 0], [0, 2, 0, 1]),
                    ([0, 1, 0, 3], [1, 0, 2, 0]),
                    ([0, 0], [0, 0]), ([2], [0]), ([0], [2])]
        for sharing in ('independent', 'shared'):
            for grid in (10, 50):
                back = V3Backbone(config(grid, sharing))
                with torch.no_grad():
                    back.source.weight.copy_(torch.arange(512).reshape(4, 128) / 64)
                # Verify both uncached inference metadata and cached replay.
                first = inputs(grid, *patterns[0])
                actual, valid = back.assemble_scene(*first, *patterns[0])
                expected, expected_valid = legacy_assembly(back.source.weight, *first, *patterns[0])
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                torch.testing.assert_close(valid, expected_valid)
                back.begin_training_inputs()
                try:
                    for esizes, rsizes in patterns:
                        with self.subTest(sharing=sharing, grid=grid, entities=esizes, resources=rsizes):
                            values = inputs(grid, esizes, rsizes)
                            for offset in (0, 7):
                                changed = [value + offset for value in values]
                                actual, valid = back.assemble_scene(*changed, esizes, rsizes)
                                expected, expected_valid = legacy_assembly(back.source.weight, *changed, esizes, rsizes)
                                self.assertEqual(actual.dtype, expected.dtype)
                                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                                torch.testing.assert_close(valid, expected_valid)
                                self.assertEqual(valid.sum(1).tolist(),
                                                 [grid * grid + e + r + 1 for e, r in zip(esizes, rsizes)])
                                self.assertEqual(int(torch.count_nonzero(actual[~valid])), 0)
                                for i, (e, r) in enumerate(zip(esizes, rsizes)):
                                    torch.testing.assert_close(actual[i, grid * grid + e + r],
                                                               changed[3][i] + back.source.weight[3],
                                                               atol=0, rtol=0)
                finally:
                    stats = back.end_training_inputs()
                frontend = 'shared' if sharing == 'shared' else 'entity'
                self.assertGreater(stats[frontend]['tensor_hits'], 0)

    def test_random_loss_gradients_for_four_inputs_and_shared_sources(self):
        esizes, rsizes = [2, 0, 3], [0, 4, 1]
        dtype_cases = [(torch.float32,) * 4, (torch.float64,) * 4,
                       (torch.bfloat16,) * 4,
                       (torch.bfloat16, torch.float32, torch.float64, torch.bfloat16)]
        for sharing in ('independent', 'shared'):
            for grid in (10, 50):
                back = V3Backbone(config(grid, sharing))
                back.begin_training_inputs()
                try:
                    for dtypes in dtype_cases:
                        with self.subTest(sharing=sharing, grid=grid, dtypes=dtypes):
                            values = [x.requires_grad_() for x in inputs(grid, esizes, rsizes, dtypes, random=True)]
                            reference_values = [x.detach().clone().requires_grad_() for x in values]
                            reference_source = back.source.weight.detach().clone().requires_grad_()
                            actual, valid = back.assemble_scene(*values, esizes, rsizes)
                            expected, expected_valid = legacy_assembly(reference_source, *reference_values, esizes, rsizes)
                            self.assertEqual(actual.dtype, expected.dtype)
                            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                            torch.testing.assert_close(valid, expected_valid)
                            weights = torch.randn_like(actual)
                            def loss(value):
                                # Include padding in the loss too: it must stay
                                # constant zero and contribute no input gradient.
                                return ((value.sin() + .03 * value.square()) * weights).sum() / math.sqrt(value.numel())
                            actual_gradients = torch.autograd.grad(loss(actual), [back.source.weight, *values])
                            expected_gradients = torch.autograd.grad(loss(expected), [reference_source, *reference_values])
                            for name, actual_gradient, expected_gradient in zip(
                                    ('source', 'spatial', 'entities', 'resources', 'global'),
                                    actual_gradients, expected_gradients):
                                # Source accumulation changes reduction order;
                                # gradients otherwise express the same function.
                                torch.testing.assert_close(actual_gradient, expected_gradient,
                                                           atol=2e-5, rtol=3e-5, msg=name)
                                self.assertGreater(float(actual_gradient.abs().sum()), 0, name)
                finally:
                    back.end_training_inputs()

    def test_forward_batch_uses_assembly_and_matches_legacy_reference(self):
        observations = [deepcopy(fixture()) for _ in range(3)]
        observations[1]['typed_entities']['entities'] = []
        observations[2]['typed_entities']['resources'] = []
        observations[2]['typed_entities']['entities'] = observations[2]['typed_entities']['entities'][:1]
        for i, observation in enumerate(observations):
            observation['context'] = dict(clock=8 * i, remaining_seconds=180 - i)
        for sharing in ('independent', 'shared'):
            back = V3Backbone(config(sharing=sharing))
            reference = deepcopy(back)
            def old(*args):
                return legacy_assembly(reference.source.weight, *args)
            with self.subTest(sharing=sharing), torch.no_grad():
                with patch.object(back, 'assemble_scene', wraps=back.assemble_scene) as assemble:
                    actual, valid = back.forward_batch(observations)
                self.assertEqual(assemble.call_count, 1)
                with patch.object(reference, 'assemble_scene', side_effect=old):
                    expected, expected_valid = reference.forward_batch(observations)
                torch.testing.assert_close(valid, expected_valid)
                torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)

    def test_input_caches_do_not_add_parameters_state_or_manifest_fields(self):
        for sharing in ('independent', 'shared'):
            model = UnifiedV3Policy(config(sharing=sharing))
            back = model.backbone
            manifest = deepcopy(model.checkpoint_manifest())
            state_keys = list(model.state_dict())
            parameters = [(name, id(p), tuple(p.shape)) for name, p in model.named_parameters()]
            # The complete pre-existing module set has no assembly parameters.
            branches = {'shared_encoder'} if sharing == 'shared' else {
                'entity_encoder', 'resource_encoder', 'global_encoder'}
            self.assertEqual(set(back._modules), branches | {
                'spatial_encoder', 'xy', 'resource_interaction', 'spatial_interaction', 'encoder', 'source'})
            model.begin_training_inputs()
            try:
                esizes, rsizes = [2, 0], [0, 3]
                values = inputs(10, esizes, rsizes, random=True)
                first, valid = back.assemble_scene(*values, esizes, rsizes)
                # Cache reuse after an update must use the current source
                # weights, never saved differentiable activations.
                with torch.no_grad():
                    back.source.weight.add_(.25)
                updated, updated_valid = back.assemble_scene(*values, esizes, rsizes)
                expected, expected_valid = legacy_assembly(back.source.weight, *values, esizes, rsizes)
                torch.testing.assert_close(updated, expected, atol=0, rtol=0)
                torch.testing.assert_close(updated_valid, expected_valid)
                self.assertFalse(torch.allclose(first[valid], updated[valid]))
                self.assertTrue(all(not value.requires_grad and value.grad_fn is None
                                    for value in back.entity_encoder._tensor_cache.values()))
                self.assertEqual(list(model.state_dict()), state_keys)
                self.assertEqual(model.checkpoint_manifest(), manifest)
                self.assertEqual([(name, id(p), tuple(p.shape)) for name, p in model.named_parameters()], parameters)
            finally:
                model.end_training_inputs()
            clone = policy_from_manifest(manifest)
            clone.load_state_dict(model.state_dict(), strict=True)
            self.assertEqual(clone.checkpoint_manifest(), manifest)
            torch.testing.assert_close(clone.backbone.assemble_scene(*values, esizes, rsizes)[0], expected)


if __name__ == '__main__':
    unittest.main()
