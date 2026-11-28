import gc
import unittest
import weakref
from copy import deepcopy
from unittest.mock import patch
import numpy as np
import torch
from training.batch_gc import BatchGarbageCollector
from training.v3_backbone import spatial_layout,batch_spatial_layout
from training.unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
from tests.test_v3_architecture import fixture


def reference_layout(positions,esizes):
    which=[];absolute=[];cells={};offset=0
    for batch,xy in enumerate(positions):
        for index,position in enumerate(xy):
            if position is None:continue
            x,y=position
            which.append(offset+index);absolute.append([x/50,y/50])
            if 0<=x<50 and 0<=y<50:
                cells.setdefault(batch*2500+int(y)*50+int(x),[]).append((offset+index,[x%1,y%1]))
        offset+=esizes[batch]
    occupied=sorted(cells);members=[];relative=[];counts=[]
    for cell in occupied:
        counts.append(len(cells[cell]))
        for index,xy in cells[cell]:members.append(index);relative.append(xy)
    return which,absolute,occupied,members,relative,counts


class RuntimeOptimizationTests(unittest.TestCase):
    def test_gc_restores_state_on_failure_and_collects_cycles_at_boundary(self):
        class Cycle:pass
        was_enabled=gc.isenabled()
        gc.enable()
        try:
            with self.assertRaisesRegex(RuntimeError,'probe'):
                with BatchGarbageCollector() as collector:
                    self.assertFalse(gc.isenabled())
                    value=Cycle();value.self=value;ref=weakref.ref(value);del value
                    self.assertIsNotNone(ref())
                    self.assertGreaterEqual(collector.collect()['collected'],1)
                    self.assertIsNone(ref())
                    raise RuntimeError('probe')
            self.assertTrue(gc.isenabled())
            gc.disable()
            with BatchGarbageCollector() as collector:
                self.assertEqual(collector.collect()['collected'],0)
            self.assertFalse(gc.isenabled())
        finally:
            if was_enabled:gc.enable()
            else:gc.disable()

    def test_spatial_layout_matches_original_order_values_and_multiplicity(self):
        generator=np.random.default_rng(17)
        positions=tuple(tuple(map(tuple,generator.integers(-1024,27000,(300,2))/512))+(None,(0.,0.),(0.,0.)) for _ in range(3))
        sizes=list(map(len,positions))
        before=reference_layout(positions,sizes);after=batch_spatial_layout(positions,sizes)
        for index,(a,b) in enumerate(zip(before,after)):
            np.testing.assert_array_equal(np.asarray(a).reshape(-1,2) if index in (1,4) else a,b)
        self.assertIs(spatial_layout(positions[0]),spatial_layout(positions[0]))
        changed=list(positions[0]);changed[-1]=(49.5,49.5)
        self.assertIsNot(spatial_layout(tuple(changed)),spatial_layout(positions[0]))

    def test_spatial_forward_and_all_gradients_match_original(self):
        torch.set_num_threads(1);torch.manual_seed(72)
        new=UnifiedV3Policy(UnifiedV3Config(recursive_encoder='gated',spatial_grid_size=10,spatial_pooling='weighted')).backbone
        old=deepcopy(new)
        observation=fixture();roots=observation['typed_entities']['entities'];sizes=[len(roots)]*2
        inputs=torch.randn(sum(sizes),128,requires_grad=True);other=inputs.detach().clone().requires_grad_()
        actual=new.spatial_compute([observation,observation],inputs,sizes)
        with patch('training.v3_backbone.batch_spatial_layout',side_effect=reference_layout):
            expected=old.spatial_compute([observation,observation],other,sizes)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=0,rtol=0)
        weight=[torch.randn_like(value) for value in actual]
        sum((v*w).sum() for v,w in zip(actual,weight)).backward()
        sum((v*w).sum() for v,w in zip(expected,weight)).backward()
        torch.testing.assert_close(inputs.grad,other.grad,atol=0,rtol=0)
        for (name,a),(other_name,b) in zip(new.named_parameters(),old.named_parameters()):
            self.assertEqual(name,other_name)
            self.assertEqual(a.grad is None,b.grad is None)
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=0,rtol=0)
