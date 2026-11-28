import unittest
from unittest.mock import patch
import torch
from types import SimpleNamespace
from coc_battle.compute import resolve_model_device,select_battle_backend
from coc_battle import HeadlessBattle

class ComputeDefaultsTests(unittest.TestCase):
    def test_gpu_first_and_explicit_cpu(self):
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=5),patch('torch.empty') as allocation:
            self.assertEqual(str(resolve_model_device()),'cuda:0')
            self.assertEqual(str(resolve_model_device('cuda:4')),'cuda:4')
            allocation.reset_mock()
            self.assertEqual(str(resolve_model_device('cpu')),'cpu')
            allocation.assert_not_called()

    def test_no_cuda_or_failed_initialization_falls_back(self):
        with patch('torch.cuda.is_available',return_value=False),patch('torch.empty') as allocation:
            self.assertEqual(str(resolve_model_device()),'cpu')
            self.assertEqual(str(resolve_model_device('cuda:0')),'cpu')
            allocation.assert_not_called()
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1),patch('torch.empty',side_effect=RuntimeError('driver initialization failed')):
            self.assertEqual(str(resolve_model_device()),'cpu')

    def test_invalid_device_is_not_silently_replaced(self):
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1):
            with self.assertRaises(ValueError):resolve_model_device('cuda:7')
        with self.assertRaises(ValueError):resolve_model_device('mps')

    def test_battle_auto_reports_actual_complete_cpu_backend(self):
        with patch('torch.cuda.is_available',return_value=False),HeadlessBattle() as env:
            self.assertEqual(env.backend,'android')
            self.assertEqual(env.compute_policy['preferred'],'android')
            self.assertEqual(env.compute_policy['fallback_reason'],None)
        self.assertEqual(select_battle_backend('auto',has_host_service=True)['actual'],'host-bionic')
        self.assertEqual(select_battle_backend('host-bionic',has_host_service=True)['fallback_reason'],None)
        with self.assertRaisesRegex(ValueError,'retired'):select_battle_backend('gpu')

    def test_retired_gpu_simulation_is_explicit_without_changing_model_gpu(self):
        with self.assertRaisesRegex(ValueError,'retired'):
            HeadlessBattle(backend='gpu',device='cuda:2')
        with patch('coc_battle.compute.resolve_model_device') as select:
            with HeadlessBattle(backend='android') as env:
                self.assertEqual(env.backend,'android')
            select.assert_not_called()

    def test_cpu_outcome_does_not_require_optional_policy_observer(self):
        with HeadlessBattle(backend='android') as env:
            env.frame={};env.env=SimpleNamespace(level=1000,mode=2000)
            calls=[]
            def call(entry,*args):
                calls.append((entry,args))
                return 163 if entry==0x105c410 else 3
            env.runtime=SimpleNamespace(read64=lambda at:{1064:3000,2072:4000}[at],call=call,
                                        mem_read=lambda at,size:{3464:(100).to_bytes(4,'little'),3442:b'\x01'}[at])
            result=env.battle_outcome()
            self.assertEqual((result['stars'],result['destruction'],result['remaining_native'],result['ended']),(3,100,163,True))
            self.assertEqual(calls,[(0x105c410,(4000,1096)),(0xd87540,(3000,))])
            env.runtime=None;env.env=None;env.frame=None

if __name__=='__main__':unittest.main()
