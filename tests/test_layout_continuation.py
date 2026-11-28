import json,tempfile,unittest
from pathlib import Path
import torch
from tools.fork_layout_run import initialize

class LayoutContinuationTests(unittest.TestCase):
    def test_preserve_weights_optimizer_rng_and_log_history(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);src=root/'baseline';dst=root/'extended';src.mkdir();dst.mkdir()
            c=dict(seed=17,lr=.0003,minimum_updates=16,patience=5)
            (src/'config.json').write_text(json.dumps(c));(src/'summary.json').write_text('{}')
            state=dict(config=c,version=42,model={'w':torch.ones(2)},optimizer={'step':42},cpu_rng=torch.get_rng_state(),history=[1,2,3])
            for name in ('latest.pt','best.pt','initial.pt'):torch.save(state,src/name)
            (src/'metrics.jsonl').write_text('{"event":"update","version":42}\n');(src/'episodes.jsonl.gz').write_bytes(b'preserved-gzip-bytes')
            new=dict(c,minimum_updates=128,patience=12,continue_from_run='baseline')
            (dst/'config.json').write_text(json.dumps(new));initialize(dst)
            loaded=torch.load(dst/'latest.pt',weights_only=False)
            self.assertEqual(loaded['config'],new);self.assertEqual(loaded['optimizer'],state['optimizer']);self.assertEqual(loaded['history'],state['history'])
            self.assertTrue(torch.equal(loaded['model']['w'],state['model']['w']));self.assertTrue(torch.equal(loaded['cpu_rng'],state['cpu_rng']))
            history=json.loads((dst/'metrics.jsonl').read_text());self.assertTrue(history['continued_history']);self.assertEqual(history['origin_run'],'baseline');self.assertEqual(history['version'],42)
            self.assertNotEqual((src/'metrics.jsonl').stat().st_ino,(dst/'metrics.jsonl').stat().st_ino)
            initialize(dst)
    def test_reject_architecture_or_optimizer_change(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);src=root/'a';dst=root/'b';src.mkdir();dst.mkdir()
            (src/'summary.json').write_text('{}');(src/'config.json').write_text('{"seed":17,"lr":0.0003}')
            (dst/'config.json').write_text('{"seed":17,"lr":0.001,"continue_from_run":"a"}')
            with self.assertRaises(ValueError):initialize(dst)
