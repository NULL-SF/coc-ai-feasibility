"""Private recursive-table updates and immutable input-cache lifecycle checks."""
from contextlib import nullcontext
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

import training.v3_set_encoder as current
from tests.test_v3_shared_frontend import recall_roots


def original_module():
    name = 'training._level_storage_original'
    if name in sys.modules:
        return sys.modules[name]
    path = (Path(__file__).resolve().parents[1] /
            'runs/v3-parallel-heads-20261124/preimage/training/v3_set_encoder.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    # Both implementations receive exactly the same semantic collection type.
    module.JsonSet = current.JsonSet
    return module


def fixture():
    repeated = {'hp': 123.5, 'name': '召回英雄_⚔', 'ready': True}
    recall = current.typed_json(list(recall_roots()))
    return [
        None, False, True, 0, -3.5, 1e6, '', 'hp', '英雄🔥',
        {}, [], current.JsonSet(()), repeated, repeated,
        current.JsonSet((repeated, repeated, deepcopy(repeated))),
        [repeated, repeated, deepcopy(repeated)],
        {'one': repeated, 'two': repeated},
        {'nested': [{'level': 13, 'hp': 100}, {'payload': [None, False, .25]}],
         'empty': {}, 'collection': current.JsonSet(({'x': .5}, {'x': .5}))},
        {'未注册属性_⚔': '名字_日本語_🏰', '名字': 'é🧙\u0000'},
        {'name': '未知字段_⚔', 'branch': '未知分支', 'status': 'known',
         'value_type': 'category', 'value': '未知字符串值'},
        *recall,
        {'recall_spell': {'level': 4,
                          'group': current.JsonSet((recall[1], recall[1], recall[0])),
                          'nested_group': current.JsonSet((recall[2], recall[2]))}},
        {'battle': recall[2], 'control': {'phase': 'battle', 'clock': 8}},
    ]


class LevelStorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.original = original_module()

    def pair(self, *, gated=True, typed=True, dtype=torch.float32):
        torch.manual_seed(20261124)
        cls = current.GatedRecursiveEncoder if gated else current.RecursiveSetEncoder
        old_cls = self.original.GatedRecursiveEncoder if gated else self.original.RecursiveSetEncoder
        options = dict(width=32, heads=4, layers=1, feedforward=128)
        if gated:
            options['typed_attributes'] = typed
        actual = cls(**options).to(dtype=dtype)
        expected = old_cls(**options).to(dtype=dtype)
        expected.load_state_dict(actual.state_dict(), strict=True)
        self.assertEqual(set(actual.state_dict()), set(expected.state_dict()))
        return actual, expected

    def assert_parameter_gradients(self, actual, expected, mode):
        rtol, atol = {'float32': (1e-4, 2e-5), 'float64': (1e-9, 1e-10),
                      'bf16': (2e-2, 2e-3)}[mode]
        references = dict(expected.named_parameters())
        for name, parameter in actual.named_parameters():
            reference = references[name]
            if parameter.grad is None or reference.grad is None:
                self.assertIsNone(parameter.grad, name)
                self.assertIsNone(reference.grad, name)
            else:
                torch.testing.assert_close(parameter.grad, reference.grad,
                                           rtol=rtol, atol=atol, msg=name)

    def compare_forward_backward(self, actual, expected, roots, mode):
        context = lambda: torch.autocast('cpu', dtype=torch.bfloat16) if mode == 'bf16' else nullcontext()
        with context():
            result = actual(roots, cache_key=('reference-case',))
        with context():
            reference = expected(roots, cache_key=('reference-case',))
        tolerance = dict(rtol=1e-6, atol=1e-6) if mode != 'float64' else dict(rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(result, reference, **tolerance)
        if result.numel():
            weight = torch.randn(result.shape, dtype=result.dtype,
                                 generator=torch.Generator().manual_seed(1741))
            (result * weight).sum().backward()
            (reference * weight).sum().backward()
        self.assert_parameter_gradients(actual, expected, mode)

    def test_gated_outputs_and_all_parameter_gradients_match_original(self):
        for typed in (False, True):
            for mode in ('float32', 'float64', 'bf16'):
                dtype = torch.float64 if mode == 'float64' else torch.float32
                for name, roots in (('mixed', fixture()), ('leaves', [None, True, 1., 'hp']),
                                    ('empty-containers', [{}, [], current.JsonSet(())]), ('no-roots', [])):
                    with self.subTest(typed=typed, mode=mode, case=name):
                        actual, expected = self.pair(typed=typed, dtype=dtype)
                        with torch.autograd.set_detect_anomaly(True):
                            self.compare_forward_backward(actual, expected, roots, mode)

    def test_generic_transformer_path_remains_compatible(self):
        for mode in ('float32', 'float64'):
            with self.subTest(mode=mode):
                actual, expected = self.pair(gated=False, dtype=torch.float64 if mode == 'float64' else torch.float32)
                self.compare_forward_backward(actual, expected, fixture(), mode)

    def test_original_graph_and_repeated_edges_are_unchanged(self):
        actual, expected = self.pair()
        packed, reference = actual.pack(fixture()), expected.pack(fixture())
        self.assertEqual(packed['node_count'], reference['node_count'])
        np.testing.assert_array_equal(packed['indices'], reference['indices'])
        np.testing.assert_array_equal(packed['leaf_ids'], reference['leaf_ids'])
        levels = np.zeros(packed['node_count'], dtype=np.int64)
        repeated_edges = 0
        for depth, (step, before) in enumerate(zip(packed['schedule'], reference['schedule'])):
            for name in ('children', 'keys', 'keyed', 'positions', 'ordered', 'owners', 'node_ids',
                         'node_kinds', 'attribute_edges', 'attribute_slots'):
                np.testing.assert_array_equal(step[name], before[name])
            levels[step['node_ids']] = depth + 1
            self.assertTrue(np.all(levels[step['children']] < depth + 1))
            self.assertEqual(step['sizes'], before['sizes'])
            start = 0
            for size in step['sizes']:
                repeated_edges += size - len(set(step['children'][start:start + size].tolist()))
                start += size
        self.assertGreater(repeated_edges, 0)
        self.assertLess(len(set(packed['indices'])), len(packed['indices']))
        self.assertGreater(len(set(levels[packed['indices']])), 3)

    def test_independent_forward_tables_support_accumulated_and_retained_backward(self):
        for mode in ('float32', 'float64', 'bf16'):
            for backward in ('combined', 'separate', 'retained'):
                with self.subTest(mode=mode, backward=backward):
                    actual, expected = self.pair(dtype=torch.float64 if mode == 'float64' else torch.float32)
                    actual.begin_training_inputs()
                    expected.begin_training_inputs()
                    roots = fixture()
                    batches = (roots, list(reversed(roots)))
                    context = lambda: torch.autocast('cpu', dtype=torch.bfloat16) if mode == 'bf16' else nullcontext()
                    with torch.autograd.set_detect_anomaly(True):
                        with context():
                            outputs = [actual(batch, cache_key=('batch', i)) for i, batch in enumerate(batches)]
                        with context():
                            references = [expected(batch, cache_key=('batch', i)) for i, batch in enumerate(batches)]
                        losses, before = [], []
                        for i, (output, reference) in enumerate(zip(outputs, references)):
                            torch.testing.assert_close(output, reference, rtol=1e-6, atol=1e-6)
                            weight = torch.randn(output.shape, dtype=output.dtype,
                                                 generator=torch.Generator().manual_seed(701 + i))
                            losses.append((output * weight).sum())
                            before.append((reference * weight).sum())
                        for selected in (losses, before):
                            if backward == 'combined':
                                sum(selected).backward()
                            else:
                                selected[0].backward(retain_graph=backward == 'retained')
                                selected[1].backward()
                                if backward == 'retained':
                                    selected[0].backward()
                    self.assert_parameter_gradients(actual, expected, mode)
                    actual.end_training_inputs()
                    expected.end_training_inputs()

    def test_lazy_cache_precision_and_inference_mode_boundaries(self):
        encoder, _ = self.pair()
        encoder.begin_training_inputs()
        calls = {'input': 0, 'constant': 0}
        def build_input():
            calls['input'] += 1
            return [1, 2]
        def build_constant():
            calls['constant'] += 1
            return torch.ones(2, dtype=encoder.types.weight.dtype)
        first = encoder.tensor('lazy', build_input, torch.float32)
        self.assertIs(first, encoder.tensor('lazy', build_input, torch.float32))
        constant = encoder.constant('lazy', build_constant)
        self.assertIs(constant, encoder.constant('lazy', build_constant))
        self.assertEqual(calls, {'input': 1, 'constant': 1})
        self.assertEqual(encoder.tensor('lazy', build_input, torch.float64).dtype, torch.float64)
        with torch.inference_mode():
            self.assertTrue(encoder.tensor('lazy', build_input, torch.float32).is_inference())
            self.assertTrue(encoder.constant('lazy', build_constant).is_inference())
        self.assertFalse(encoder.tensor('lazy', build_input, torch.float32).is_inference())
        self.assertFalse(encoder.constant('lazy', build_constant).is_inference())
        with self.assertRaises(ValueError):
            encoder.constant('learned', lambda: encoder.types.weight.sum(0))
        encoder.double()
        self.assertIsNone(encoder._tensor_cache)
        encoder.begin_training_inputs()
        self.assertEqual(encoder.constant('lazy', build_constant).dtype, torch.float64)
        stats = encoder.end_training_inputs()
        self.assertGreater(stats['tensor_bytes'], 0)
        self.assertIsNone(encoder._tensor_cache)

    def test_warm_cache_reuses_constants_but_recomputes_learned_values(self):
        actual, expected = self.pair()
        roots = fixture()
        actual.begin_training_inputs()
        with patch.object(current, 'sinusoidal', wraps=current.sinusoidal) as positions:
            first = actual(roots, cache_key='warm')
            self.assertGreater(positions.call_count, 0)
            positions.reset_mock()
            first[:, 0].sum().backward()
            actual.zero_grad(set_to_none=True)
            with torch.no_grad():
                actual.gate.weight.add_(torch.randn_like(actual.gate.weight) * .01)
            expected.load_state_dict(actual.state_dict(), strict=True)
            second = actual(roots, cache_key='warm')
            self.assertEqual(positions.call_count, 0)
        reference = expected(roots)
        torch.testing.assert_close(second, reference, rtol=1e-6, atol=1e-6)
        self.assertFalse(torch.equal(first, second))
        second[:, 0].sum().backward()
        reference[:, 0].sum().backward()
        self.assert_parameter_gradients(actual, expected, 'float32')
        stats = actual.end_training_inputs()
        self.assertEqual(stats['pack_misses'], 1)
        self.assertEqual(stats['pack_hits'], 1)
        self.assertGreater(stats['tensor_hits'], 0)

    def test_inference_cache_inputs_do_not_break_subsequent_backward(self):
        actual, _ = self.pair()
        actual.begin_training_inputs()
        with torch.inference_mode():
            actual(fixture(), cache_key='mode-change')
        output = actual(fixture(), cache_key='mode-change')
        output[:, 0].sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in actual.parameters() if p.grad is not None))
        actual.end_training_inputs()

    def test_set_pool_cached_inputs_preserve_outputs_and_gradients(self):
        torch.manual_seed(27)
        actual = current.SetTransformer(width=32, heads=4, feedforward=128)
        expected = self.original.SetTransformer(width=32, heads=4, feedforward=128)
        expected.load_state_dict(actual.state_dict(), strict=True)
        cache, _ = self.pair()
        cache.begin_training_inputs()
        value = torch.randn(5, 32, requires_grad=True)
        before = value.detach().clone().requires_grad_()
        result = actual(value, sizes=[0, 1, 0, 4], tensor=cache.tensor, constant=cache.constant)
        reference = expected(before, sizes=[0, 1, 0, 4])
        torch.testing.assert_close(result, reference)
        weight = torch.randn_like(result)
        (result * weight).sum().backward()
        (reference * weight).sum().backward()
        torch.testing.assert_close(value.grad, before.grad)
        self.assert_parameter_gradients(actual, expected, 'float32')
        self.assertGreater(cache._tensor_bytes, 0)
        actual(value.detach(), sizes=[0, 1, 0, 4], tensor=cache.tensor, constant=cache.constant)
        self.assertGreater(cache._stats['tensor_hits'], 0)


if __name__ == '__main__':
    unittest.main()
