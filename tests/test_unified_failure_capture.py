"""Failed updates retain replay evidence and never mask the original exception."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import torch

from training.unified_run import update_with_failure_capture


class FailureCaptureTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        self.out=Path(self.directory.name)
        self.observation=dict(phase='battle',nested=dict(recalled_hero=dict(hp=171.5)),tensor=torch.tensor([2.,3.]))
        self.batch=[dict(version=53,group_advantage=.25,steps=[dict(
            observation=self.observation,action=dict(operation='wait',quantity=2),log_prob=-3.14592653589793)])]
        self.learner=SimpleNamespace(version=53,total_optimizer_steps=212,update=Mock())
        self.manifest=dict(arguments=dict(precision='bf16',learner_microbatches=[32]*4),sources={'source':'hash'})

    def update(self):
        with redirect_stderr(io.StringIO()):
            return update_with_failure_capture(self.learner,self.batch,self.out,precision='bf16',run_manifest=self.manifest)

    def test_success_has_no_file_or_serialization(self):
        expected=dict(version=54);self.learner.update.return_value=expected
        with patch('training.unified_run.torch.save') as save:
            self.assertIs(self.update(),expected)
        save.assert_not_called();self.learner.update.assert_called_once_with(self.batch)
        self.assertEqual(list(self.out.iterdir()),[])

    def test_failure_saves_complete_replay_and_rethrows_same_exception(self):
        error=RuntimeError('Sampling/replay probability mismatch: injected')
        self.learner.update.side_effect=error
        for name in ('initial.pt','latest.pt'):(self.out/name).write_bytes(b'checkpoint unchanged')
        with self.assertRaises(RuntimeError) as caught:self.update()
        self.assertIs(caught.exception,error)
        paths=list(self.out.glob('failed-update-batch-53-*.pt'));self.assertEqual(len(paths),1)
        payload=torch.load(paths[0],weights_only=False)
        self.assertEqual(payload['schema'],'unified-failed-update-batch-v1')
        self.assertEqual((payload['batch_version'],payload['version_at_failure']),(53,53))
        self.assertEqual((payload['optimizer_steps_before'],payload['optimizer_steps_at_failure']),(212,212))
        self.assertEqual((payload['episode_count'],payload['decision_count'],payload['precision']),(1,1,'bf16'))
        self.assertEqual(payload['run_manifest'],self.manifest)
        row=payload['batch'][0]['steps'][0];expected=self.batch[0]['steps'][0]
        self.assertEqual((row['log_prob'],row['action']),(expected['log_prob'],expected['action']))
        self.assertEqual(row['observation']['nested'],self.observation['nested'])
        torch.testing.assert_close(row['observation']['tensor'],self.observation['tensor'],rtol=0,atol=0)
        self.assertIn('RuntimeError: Sampling/replay probability mismatch: injected',payload['traceback'])
        self.assertEqual(payload['error'],repr(error))
        self.assertFalse(list(self.out.glob('*.tmp')))
        for name in ('initial.pt','latest.pt'):self.assertEqual((self.out/name).read_bytes(),b'checkpoint unchanged')

    def test_partial_epoch_progress_is_distinguished_and_repeated_failures_retained(self):
        error=RuntimeError('second epoch failed')
        def update(batch):
            self.learner.total_optimizer_steps+=1
            batch[0]['steps'][0]['observation']['prepared']=True
            raise error
        self.learner.update.side_effect=update
        for _ in range(2):
            with self.assertRaises(RuntimeError) as caught:self.update()
            self.assertIs(caught.exception,error)
        payloads=[torch.load(p,weights_only=False) for p in self.out.glob('failed-update-batch-53-*.pt')]
        self.assertEqual(len(payloads),2)
        self.assertEqual(sorted((p['optimizer_steps_before'],p['optimizer_steps_at_failure']) for p in payloads),[(212,213),(213,214)])
        self.assertTrue(all(p['batch'][0]['steps'][0]['observation']['prepared'] for p in payloads))

    def test_capture_failure_never_masks_original_or_publishes_partial_dump(self):
        original=RuntimeError('original replay failure');self.learner.update.side_effect=original
        for stage in ('save','replace'):
            with self.subTest(stage=stage):
                target='training.unified_run.torch.save' if stage=='save' else 'training.unified_run.Path.replace'
                with patch(target,side_effect=OSError('injected disk failure')):
                    with self.assertRaises(RuntimeError) as caught:self.update()
                self.assertIs(caught.exception,original)
                self.assertEqual(list(self.out.iterdir()),[])


if __name__=='__main__':unittest.main()
