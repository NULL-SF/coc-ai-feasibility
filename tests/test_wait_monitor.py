import gzip,json,tempfile,unittest
from pathlib import Path
from tools.monitor_wait_comparison import JournalCache,summarize_run

class WaitMonitorTests(unittest.TestCase):
 def test_incremental_open_and_concatenated_gzip(self):
  with tempfile.TemporaryDirectory() as root:
   path=Path(root)/'episodes.gz';cache=JournalCache()
   def row(version):return dict(version=version,label='train',decisions=1,action_counts={'wait':1},journal=[dict(step=0,ticks=16,forced=False,selected_wait_ticks=16,commands=[])])
   with gzip.open(path,'wb') as stream:
    stream.write((json.dumps(row(0))+'\n').encode());stream.flush();cache.update(path);self.assertEqual(cache.episodes,1)
    cache.update(path);self.assertEqual(cache.episodes,1)
    stream.write((json.dumps(row(1))+'\n').encode());stream.flush();cache.update(path);self.assertEqual(cache.episodes,2)
   with gzip.open(path,'ab') as stream:stream.write((json.dumps(row(2))+'\n').encode())
   cache.update(path);self.assertEqual(cache.episodes,3);self.assertEqual(cache.hist['16'],3)
 def test_resumed_partial_batch_excluded_and_recheck_separate(self):
  with tempfile.TemporaryDirectory() as root:
   run=Path(root)/'th11-complete-short-wait';run.mkdir();(run/'config.json').write_text(json.dumps(dict(batch_battles=2)))
   def episode(pid,stars,stamp):return dict(event='episode',version=2,process_id=pid,timestamp=stamp,label='train',stars=stars,damage=stars*30,score=stars*2,remaining=50,decisions=1)
   def validation(v,stamp):return dict(event='validation',version=v,timestamp=stamp,cases=8,three_star_rate=.25,mean_stars=2,mean_damage=80,mean_score=4.8)
   rows=[validation(0,1),episode(10,0,2),episode(20,3,3),episode(20,3,4),dict(event='update',version=3,process_id=20,timestamp=5,episodes=2,combat={},rollout_workers=20,collection_seconds=2,optimizer_seconds=1),validation(4,6),validation(0,7)]
   (run/'metrics.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
   data=summarize_run(run,JournalCache(single_wait=True));self.assertEqual(data['train'][0]['three_star_rate'],1);self.assertEqual(data['train'][0]['cases'],2)
   self.assertEqual(data['provenance']['observed_train_episodes'],3);self.assertEqual(data['provenance']['effective_train_battles'],2)
   self.assertEqual([x['version'] for x in data['validation']],[0,4]);self.assertEqual(len(data['selected_rechecks']),1)
