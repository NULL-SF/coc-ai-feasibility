import json,tempfile,unittest
from pathlib import Path
from tools.current_best_policy import publish,validation_rank

class CurrentBestTests(unittest.TestCase):
    def test_validation_selection_ignores_test_and_waiting_candidates(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'study-plan.json').write_text(json.dumps(dict(run_names=['a','b','waiting'])))
            for name,val,test in [('a',2.,7.),('b',3.,1.)]:
                d=root/name;d.mkdir();(d/'best.pt').write_bytes(name.encode())
                summary=dict(full_validation=dict(mean_score=val,mean_stars=val/2-.2,mean_damage=40.,cases=100),test=dict(mean_score=test),best_checkpoint=str(d/'best.pt'),selected_version=16,config=dict(seed=17))
                (d/'summary.json').write_text(json.dumps(summary))
            result=publish(root);self.assertEqual(result['run'],'b');self.assertTrue(result['provisional'])
            self.assertEqual((root/'current-best-policy.pt').read_bytes(),b'b')
            self.assertEqual(publish(root)['timestamp'],result['timestamp'])

    def test_stars_outrank_damage_and_time_is_last_tiebreaker(self):
        fewer_stars=dict(mean_stars=1.,mean_damage=95.,mean_score=2.95)
        more_stars=dict(mean_stars=1.1,mean_damage=60.,mean_score=2.8)
        self.assertGreater(validation_rank(more_stars),validation_rank(fewer_stars))
        a=dict(mean_stars=1.,mean_damage=50.,mean_score=2.51)
        b=dict(mean_stars=1.,mean_damage=50.,mean_score=2.52)
        self.assertGreater(validation_rank(b),validation_rank(a))
