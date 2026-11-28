"""Actor snapshots remain the exact input used by gradient replay."""
from concurrent.futures import Future
from queue import Queue
import unittest
from training.process_rollout import ProcessRollouts

class ReplayReuseTest(unittest.TestCase):
    def pool(self,message):
        pool=object.__new__(ProcessRollouts)
        pool.results=Queue();pool.results.put(message);pool.results.put(None)
        pool.closed=False;pool.processes=[];pool.delta_decoders={}
        pool.hidden={7:None};pool.generators={};pool.device_for_episode={7:0}
        pool.pending={7:Future()};pool.replay_nodes={7:{'raw':'node'}}
        pool.replay_snapshots_reused=0
        return pool

    def test_exact_actor_snapshot_restored_in_action_order_and_released(self):
        snapshot0={'typed_entities':{'tick':1}};snapshot1={'typed_entities':{'tick':2}}
        steps=[{'observation':{'_actor_replay_token':0},'action':{'resource':2}},
               {'observation':{'_actor_replay_token':1},'action':{'resource':3}}]
        pool=self.pool(('result',7,({'score':3.},steps)))
        pool.replay_observations={7:{0:snapshot0,1:snapshot1}};future=pool.pending[7]
        pool._collect_loop()
        _,replayed=future.result()
        self.assertIs(replayed[0]['observation'],snapshot0)
        self.assertIs(replayed[1]['observation'],snapshot1)
        self.assertEqual(pool.replay_snapshots_reused,2)
        self.assertFalse(pool.replay_observations);self.assertFalse(pool.replay_nodes)
        self.assertFalse(pool.pending)

    def test_failed_episode_releases_snapshots_and_propagates_error(self):
        pool=self.pool(('error',7,'engine failure'));pool.replay_observations={7:{0:{}}}
        future=pool.pending[7];pool._collect_loop()
        with self.assertRaisesRegex(RuntimeError,'engine failure'):future.result()
        self.assertFalse(pool.replay_observations);self.assertFalse(pool.replay_nodes)
