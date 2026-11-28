"""Quantity packing preserves masks, shared parameters, and all gradients."""
from contextlib import nullcontext
from copy import deepcopy
import math
import unittest

import numpy as np
import torch

from training.parallel_quantity_scores import build_quantity_layout, parallel_quantity_logits
from training.unified_parallel_policy import (EXPONENTIAL_WAIT, LINEAR_WAIT,
                                             ParallelQuantityHead, PolicyScoreLinear)


def expanded_reference(head, queries, maximum, waits):
    """Previous candidate-expanded scoring, including shared unique keys."""
    types = list(dict.fromkeys(zip(maximum, waits)))
    lookup = {key: i for i, key in enumerate(types)}
    inverse = torch.tensor([lookup[k] for k in zip(maximum, waits)])
    values = torch.arange(1, max(maximum) + 1)
    keys = head.embeddings(values[None].expand(len(types), -1),
                           torch.tensor([k[0] for k in types])[:, None],
                           torch.tensor([k[1] for k in types])[:, None]).index_select(0, inverse)
    result = (queries.float()[:, None] * keys.float()).sum(-1) / math.sqrt(queries.shape[-1])
    result = result + head.bias(keys).float().squeeze(-1)
    return result.masked_fill(values[None] > torch.tensor(maximum)[:, None], -torch.inf)


class ParallelQuantityScoresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @staticmethod
    def head(encoding):
        head = ParallelQuantityHead(16, encoding=encoding)
        head.query[-1] = PolicyScoreLinear(head.query[-1])
        head.bias = PolicyScoreLinear(head.bias)
        return head

    def test_masks_scores_and_all_gradients_match_expanded_reference(self):
        # Repeated supports reuse keys, while the same maximum with a different
        # wait flag must remain a distinct key type. Row order is noncontiguous.
        for encoding, maximum in ((LINEAR_WAIT, [3, 2048, 1, 3, 3, 17, 1]),
                                  (EXPONENTIAL_WAIT, [3, 9, 1, 3, 3, 17, 1])):
            waits = [False, True, False, False, True, False, False]
            for mode in ('fp32', 'bf16'):
                with self.subTest(encoding=encoding, mode=mode):
                    torch.manual_seed(17)
                    actual = self.head(encoding); reference = deepcopy(actual)
                    contexts = torch.randn(len(maximum), 16, requires_grad=True)
                    source = contexts.detach().clone().requires_grad_()
                    layout = build_quantity_layout(maximum, waits)
                    context = lambda: torch.autocast('cpu', dtype=torch.bfloat16) if mode == 'bf16' else nullcontext()
                    with context():
                        scores = parallel_quantity_logits(actual, actual.query(contexts), layout)
                        expected = expanded_reference(reference, reference.query(source), maximum, waits)
                    self.assertEqual(scores.dtype, torch.float32)
                    torch.testing.assert_close(torch.isneginf(scores), torch.isneginf(expected))
                    torch.testing.assert_close(scores, expected, atol=2e-6, rtol=2e-5)
                    # A linear probe gives nonzero derivatives for every map.
                    # Softmax cancels additive value-bias directions exactly;
                    # BF16 residuals there cannot support relative-error tests.
                    coefficients = torch.randn_like(scores)
                    (torch.where(torch.isfinite(scores), scores, 0) * coefficients).sum().backward()
                    (torch.where(torch.isfinite(expected), expected, 0) * coefficients).sum().backward()
                    pairs = [('contexts', contexts.grad, source.grad)]
                    for (name, parameter), expected_parameter in zip(actual.named_parameters(), reference.parameters()):
                        self.assertEqual(parameter.grad is None, expected_parameter.grad is None, name)
                        if parameter.grad is not None:
                            pairs.append((name, parameter.grad, expected_parameter.grad))
                    for name, gradient, expected_gradient in pairs:
                        if mode == 'fp32':
                            torch.testing.assert_close(gradient, expected_gradient, msg=name, atol=2e-5, rtol=2e-5)
                        else:
                            # One BF16 rounding unit is about 0.78%. Shared-key
                            # gradient sums move that rounding to a new stage.
                            error = gradient - expected_gradient
                            self.assertLess(float(error.norm() / expected_gradient.norm().clamp_min(1e-12)), .01, name)
                            self.assertLess(float(error.abs().max() / expected_gradient.abs().max().clamp_min(1e-12)), .01, name)
                    if mode == 'bf16':
                        gradient = torch.cat([g.flatten() for _, g, _ in pairs])
                        expected_gradient = torch.cat([g.flatten() for _, _, g in pairs])
                        self.assertLess(float((gradient - expected_gradient).norm() / expected_gradient.norm()), .005)

    def test_uniform_support_and_single_embedding_bias_calls(self):
        head = self.head(LINEAR_WAIT)
        torch.nn.init.zeros_(head.query[-1].weight)
        torch.nn.init.zeros_(head.query[-1].bias)
        torch.nn.init.zeros_(head.bias.weight)
        torch.nn.init.zeros_(head.bias.bias)
        maximum = [1, 5, 2048, 5, 1]
        layout = build_quantity_layout(maximum, [False, False, True, False, False])
        observed = []
        handles = [module.register_forward_hook(lambda module, args, out: observed.append((type(module).__name__, out.shape)))
                   for module in (head.values, head.bias)]
        try:
            scores = parallel_quantity_logits(head, head.query(torch.randn(5, 16)), layout)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(len(observed), 2)
        self.assertEqual(observed[0][1], (1 + 5 + 2048, 16))
        probabilities = scores.softmax(-1)
        for row, count in enumerate(maximum):
            torch.testing.assert_close(probabilities[row, :count], torch.full((count,), 1 / count))
            self.assertTrue(torch.all(probabilities[row, count:] == 0))
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(5))

    def test_empty_and_invalid_layouts(self):
        head = self.head(LINEAR_WAIT)
        empty = build_quantity_layout([], [])
        self.assertEqual(parallel_quantity_logits(head, torch.empty(0, 16), empty).shape, (0, 0))
        for maximum, waits in (([0], [False]), ([2], []), ([[2]], [[False]])):
            with self.assertRaises(ValueError):
                build_quantity_layout(maximum, waits)
        with self.assertRaises(ValueError):
            parallel_quantity_logits(head, torch.randn(2, 16), build_quantity_layout([3], [False]))


if __name__ == '__main__':
    unittest.main()
