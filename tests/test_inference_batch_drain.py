import unittest,time
import torch
from queue import Empty,Queue
from types import SimpleNamespace
from training.process_rollout import ProcessRollouts

class BatchDrainTests(unittest.TestCase):
    def test_slow_decode_does_not_discard_already_queued_batch(self):
        class Requests:
            def __init__(self):self.rows=[(i,i,{},False) for i in range(4)]+[None]
            def get(self,timeout=None):
                if not self.rows:raise Empty
                time.sleep(.004)
                return self.rows.pop(0)
            def get_nowait(self):return self.get()
        observed=[]
        class Actor:
            device=torch.device('cpu')
            def act_batch(self,observations,hiddens,**kwargs):
                observed.append(len(observations));return [({},0.,0.,None) for _ in observations]
        pool=SimpleNamespace(requests=Requests(),max_batch=8,wait_seconds=.001,model=Actor(),hidden={},generators={},responses=[Queue() for _ in range(4)],calls=0,batches=0,max_observed_batch=0,inference_seconds=0.)
        pool.packed_trajectories=False
        pool.inference_models=[pool.model];pool.inference_executor=None
        pool.device_for_episode={i:0 for i in range(4)};pool.device_calls=[0]
        ProcessRollouts._infer_loop(pool)
        self.assertEqual(observed,[4]);self.assertEqual(pool.calls,4)
        self.assertTrue(all(q.get_nowait()[0]=='ok' for q in pool.responses))

if __name__=='__main__':unittest.main()
