"""Architecture defaults and replay runtime settings survive worker rebuilding."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from training.unified_run import parse_arguments,build_model,wait_timing,apply_timing_transition,configure_precision,LINEAR_WAIT_ENCODING,EXPONENTIAL_WAIT_ENCODING
from training.unified_learner import UnifiedGRPOLearner
from training.unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
from training import unified_parallel_learner as workers


class UnifiedRunConfigTests(unittest.TestCase):
    def parse(self,*arguments):
        return parse_arguments(['--output','unused-test-output',*arguments])

    def preserve_backend_settings(self):
        original=(torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,
                  torch.backends.cudnn.allow_tf32)
        def restore():
            torch.set_float32_matmul_precision(original[0])
            torch.backends.cuda.matmul.allow_tf32=original[1];torch.backends.cudnn.allow_tf32=original[2]
        self.addCleanup(restore)

    def test_fp32_configuration_disables_all_tf32(self):
        self.preserve_backend_settings()
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
        actual=configure_precision('fp32')
        self.assertEqual(actual,dict(compute_precision='fp32',matmul_precision='highest',matmul_tf32=False,cudnn_tf32=False))
        self.assertEqual(torch.get_float32_matmul_precision(),'highest')
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32);self.assertFalse(torch.backends.cudnn.allow_tf32)

    def test_bf16_configuration_preserves_existing_backend_settings(self):
        self.preserve_backend_settings()
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
        self.assertEqual(configure_precision('bf16'),dict(compute_precision='bf16',matmul_precision='high',matmul_tf32=True,cudnn_tf32=True))

    def test_default_fp32_and_explicit_bf16_compatibility(self):
        for architecture in ('legacy','v3','v3-light','v3-parallel'):
            self.assertEqual(self.parse('--architecture',architecture).precision,'fp32')
            self.assertEqual(self.parse('--architecture',architecture,'--precision','bf16').precision,'bf16')

    def test_fp32_backend_settings_reach_persistent_worker(self):
        self.preserve_backend_settings()
        original=(workers._learner,torch.get_num_threads())
        def restore_worker():
            workers._learner=original[0];torch.set_num_threads(original[1])
        self.addCleanup(restore_worker)
        configure_precision('fp32')
        model=build_model(self.parse('--architecture','v3-parallel','--precision','fp32'))
        model.compute_precision='fp32'
        with patch.object(workers,'ProcessPoolExecutor') as executor:
            workers.RemoteLearners(model,['cpu'],window=256,clip=.2,entropy=.003)
        manifest,device,arguments,runtime=executor.call_args.kwargs['initargs']
        self.assertEqual({key:runtime[key] for key in ('compute_precision','matmul_precision','matmul_tf32','cudnn_tf32')},
                         dict(compute_precision='fp32',matmul_precision='highest',matmul_tf32=False,cudnn_tf32=False))
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
        workers._initialize(manifest,device,arguments,runtime)
        self.assertEqual(workers._learner.model.compute_precision,'fp32')
        self.assertEqual(torch.get_float32_matmul_precision(),'highest')
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32);self.assertFalse(torch.backends.cudnn.allow_tf32)

    def test_existing_architecture_defaults_unchanged(self):
        for architecture,window in [('legacy',64),('v3',256),('v3-light',256)]:
            args=self.parse('--architecture',architecture)
            self.assertEqual((args.spatial_grid_size,args.attribute_encoding,args.spatial_pooling,args.frontend_sharing),
                             (50,'json','mean','independent'))
            self.assertEqual(args.replay_window,window)
            self.assertEqual(args.tick_unit,8)
            self.assertIsNone(args.replay_batch_limit)
            self.assertIsNone(args.replay_token_budget)

    def test_parallel_defaults_and_explicit_limits(self):
        args=self.parse('--architecture','v3-parallel')
        self.assertEqual((args.spatial_grid_size,args.attribute_encoding,args.spatial_pooling,args.frontend_sharing),
                         (10,'typed','weighted','shared'))
        self.assertEqual((args.replay_window,args.replay_batch_limit,args.replay_token_budget),(256,32,128000))
        self.assertEqual(args.tick_unit,1)
        args=self.parse('--architecture','v3-parallel','--replay-batch-limit','64','--replay-token-budget','64000')
        self.assertEqual((args.replay_batch_limit,args.replay_token_budget),(64,64000))
        for extra in [('--spatial-grid-size','50'),('--attribute-encoding','json'),('--frontend-sharing','independent'),
                      ('--spatial-pooling','mean'),('--tick-unit','2'),('--replay-batch-limit','0'),('--replay-token-budget','0'),('--replay-window','0')]:
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                self.parse('--architecture','v3-parallel',*extra)
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            self.parse('--architecture','legacy','--replay-batch-limit','128')

    def test_explicit_timing_and_model_encoding_match(self):
        torch.set_num_threads(1)
        for tick,encoding in ((1,LINEAR_WAIT_ENCODING),(8,EXPONENTIAL_WAIT_ENCODING)):
            args=self.parse('--architecture','v3-parallel','--tick-unit',str(tick))
            self.assertEqual(args.tick_unit,tick)
            model=build_model(args)
            self.assertEqual(model.checkpoint_manifest()['wait_quantity_encoding'],encoding)
            self.assertEqual(wait_timing(tick)['wait_quantity_encoding'],encoding)
        self.assertEqual(wait_timing(1)['wait_schedule'],dict(kind='linear',minimum=1,maximum=2048,step=1,unit='native_tick'))
        self.assertEqual(wait_timing(8)['wait_schedule'],[8,16,32,64,128,256,512,1024,2048])
        self.assertEqual(self.parse('--architecture','legacy','--tick-unit','1').tick_unit,1)

    def test_resume_rejects_unmigrated_wait_semantics_and_accepts_explicit_tick8(self):
        torch.set_num_threads(1)
        old=UnifiedGRPOLearner(build_model(self.parse('--architecture','v3-parallel','--tick-unit','8')))
        new=UnifiedGRPOLearner(build_model(self.parse('--architecture','v3-parallel')))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'tick8.pt';old.save(checkpoint)
            self.assertEqual(old.load(checkpoint)['manifest']['wait_quantity_encoding'],EXPONENTIAL_WAIT_ENCODING)
            with self.assertRaisesRegex(ValueError,'Incompatible unified checkpoint manifest'):
                new.load(checkpoint)

    def test_timing_migration_records_semantics_and_resets_best(self):
        previous=dict(tick_unit=8,wait_schedule=[8*2**i for i in range(9)],best_version=32,best_selection_key=[1,2,3])
        run=dict(**wait_timing(1),best_version=32,best_selection_key=[1,2,3])
        self.assertTrue(apply_timing_transition(run,previous,version=55,optimizer_steps=220))
        transition=run['timing_transition']
        self.assertEqual((transition['from_tick_unit'],transition['to_tick_unit']),(8,1))
        self.assertEqual((transition['from_wait_quantity_encoding'],transition['to_wait_quantity_encoding']),
                         (EXPONENTIAL_WAIT_ENCODING,LINEAR_WAIT_ENCODING))
        self.assertEqual(transition['from_wait_schedule'],previous['wait_schedule'])
        self.assertEqual(transition['to_wait_schedule'],wait_timing(1)['wait_schedule'])
        self.assertEqual((transition['at_batch'],transition['optimizer_step']),(55,220))
        self.assertNotIn('best_version',run);self.assertNotIn('best_selection_key',run)
        unchanged=dict(**wait_timing(8),best_version=32,best_selection_key=[1,2,3])
        self.assertFalse(apply_timing_transition(unchanged,previous,version=55,optimizer_steps=220))
        self.assertEqual(unchanged['best_version'],32);self.assertNotIn('timing_transition',unchanged)

    def test_persistent_worker_receives_replay_runtime_limits(self):
        torch.set_num_threads(1)
        model=UnifiedV3Policy(UnifiedV3Config(recursive_encoder='gated',spatial_grid_size=10,
                                             attribute_encoding='typed',spatial_pooling='weighted',frontend_sharing='shared'))
        model.replay_batch_limit=128;model.replay_token_budget=128000;model.compute_precision='bf16'
        with patch.object(workers,'ProcessPoolExecutor') as executor:
            remote=workers.RemoteLearners(model,['cpu'],window=256,clip=.2,entropy=.003)
        manifest,device,arguments,runtime=executor.call_args.kwargs['initargs']
        self.assertEqual(runtime['batching'],dict(replay_batch_limit=128,replay_token_budget=128000))
        original=(workers._learner,torch.get_num_threads(),torch.get_float32_matmul_precision(),
                  torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        try:
            workers._initialize(manifest,device,arguments,runtime)
            rebuilt=workers._learner.model
            self.assertEqual(rebuilt.checkpoint_manifest(),model.checkpoint_manifest())
            self.assertEqual((rebuilt.replay_batch_limit,rebuilt.replay_token_budget),(128,128000))
            self.assertEqual(rebuilt.compute_precision,'bf16')
            self.assertEqual(workers._learner.window,256)
        finally:
            workers._learner=original[0]
            torch.set_num_threads(original[1]);torch.set_float32_matmul_precision(original[2])
            torch.backends.cuda.matmul.allow_tf32=original[3];torch.backends.cudnn.allow_tf32=original[4]


if __name__=='__main__':unittest.main()
