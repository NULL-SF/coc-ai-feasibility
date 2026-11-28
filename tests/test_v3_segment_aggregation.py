"""Contiguous sums preserve recursive contents and repeated-reference gradients."""
from contextlib import nullcontext
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training.v3_set_encoder import GatedRecursiveEncoder, JsonSet


def scatter_reference(self, values, step, depth, tensor, fixed):
    """Former implementation: independently scatter all occurrence edges."""
    owners = tensor((depth, 'owners'), step['owners'], torch.long)
    counts = tensor((depth, 'counts'), lambda: np.asarray(step['sizes'])[:, None], values.dtype)
    total = values.new_zeros((len(step['sizes']), self.width)).index_add(0, owners, values)
    gated = values.new_zeros(total.shape).index_add(0, owners, values * torch.sigmoid(self.gate(values)))
    scale = fixed((depth, 'count-scale'), lambda: counts.clamp_min(1).sqrt())
    pooled = self.aggregate(torch.cat((total / scale, gated / scale,
                                      fixed((depth, 'log-counts'), lambda: counts.log1p()),
                                      fixed((depth, 'nonempty'), lambda: (counts > 0).to(values.dtype))), -1))
    return pooled + self.types(tensor((depth, 'kinds'), step['node_kinds'], torch.long))


class SegmentAggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def tensor(self, name, value, dtype):
        return torch.as_tensor(value() if callable(value) else value, dtype=dtype)

    @staticmethod
    def fixed(name, build):
        return build()

    def check_gradients(self, actual, reference, atol=2e-6, rtol=2e-5):
        for (name, parameter), expected in zip(actual.named_parameters(), reference.parameters()):
            self.assertEqual(parameter.grad is None, expected.grad is None, name)
            if parameter.grad is not None:
                torch.testing.assert_close(parameter.grad, expected.grad, atol=atol, rtol=rtol, msg=name)

    def test_empty_nonuniform_and_repeated_edges_match_scatter(self):
        # The same source row appears in different containers and repeatedly
        # inside one container; gradients must sum every occurrence.
        for mode in ('fp32', 'fp64', 'bf16'):
            for sizes in ([0, 1, 7, 2, 0, 4], [0, 0, 0]):
                with self.subTest(mode=mode, sizes=sizes):
                    torch.manual_seed(8)
                    dtype = torch.float64 if mode == 'fp64' else torch.float32
                    model = GatedRecursiveEncoder(width=16, heads=4, feedforward=32).to(dtype=dtype)
                    reference = deepcopy(model)
                    source = torch.randn(7, 16, dtype=dtype, requires_grad=True)
                    source_ref = source.detach().clone().requires_grad_()
                    indices = torch.tensor([i % 7 for i in range(sum(sizes))], dtype=torch.long)
                    step = dict(sizes=sizes, owners=np.repeat(np.arange(len(sizes)), sizes),
                                node_kinds=np.asarray([4 + i % 3 for i in range(len(sizes))]))
                    context = lambda: torch.autocast('cpu', dtype=torch.bfloat16) if mode == 'bf16' else nullcontext()
                    with context():
                        actual = model._aggregate_values(source.index_select(0, indices), step, 0, self.tensor, self.fixed)
                        expected = scatter_reference(reference, source_ref.index_select(0, indices), step, 0, self.tensor, self.fixed)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    coefficient = torch.linspace(-1, 2, actual.numel(), dtype=dtype).reshape_as(actual)
                    (actual * coefficient).sum().backward()
                    (expected * coefficient).sum().backward()
                    self.check_gradients(model, reference, atol=0, rtol=0)
                    torch.testing.assert_close(source.grad, source_ref.grad, atol=0, rtol=0)
                    self.assertTrue(torch.isfinite(actual).all())

    def test_nested_complete_graph_and_repeated_references_match_scatter(self):
        hero = {'type': 'queen', 'hp': 1234, 'equipment': {'type': 'mirror', 'level': 18},
                'unknown_字段': {'value': None, 'status': 'unknown'}}
        recall = {'type': 'recall', 'heroes': JsonSet((hero, hero)), 'count': 2,
                  'empty': JsonSet(()), 'ordered': [3, 1, 3]}
        roots = [recall, hero, {'troops': JsonSet((hero, recall, hero))}, {}, [], JsonSet(())]
        for mode in ('fp32', 'bf16'):
            with self.subTest(mode=mode):
                torch.manual_seed(11)
                model = GatedRecursiveEncoder(width=16, heads=4, feedforward=32, typed_attributes=True)
                reference = deepcopy(model)
                packed = model.pack(roots)
                for step in packed['schedule']:
                    self.assertTrue(all(n >= 0 for n in step['sizes']))
                    self.assertEqual(sum(step['sizes']), len(step['children']))
                    np.testing.assert_array_equal(step['owners'], np.repeat(np.arange(len(step['sizes'])), step['sizes']))
                context = lambda: torch.autocast('cpu', dtype=torch.bfloat16) if mode == 'bf16' else nullcontext()
                with context():
                    actual = model(roots)
                    with patch.object(GatedRecursiveEncoder, '_aggregate_values', scatter_reference):
                        expected = reference(roots)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                coefficient = torch.linspace(-2, 1, actual.numel()).reshape_as(actual)
                (actual * coefficient).sum().backward()
                (expected * coefficient).sum().backward()
                self.check_gradients(model, reference, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
