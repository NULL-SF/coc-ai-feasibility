"""Process sampling preserves per-episode recurrence and owned-process cleanup."""
from concurrent.futures import Future
from queue import Queue
from threading import Thread
import os,signal,subprocess,unittest
import torch
from training.process_rollout import ProcessRollouts,_pidfd_open,_pidfd_signal
from training.spatial_models import SharedSpatialPolicy
from training.curriculum import make_task
from coc_battle.spatial import SpatialObserver

class ProcessSamplerTests(unittest.TestCase):
    def test_pidfd_signals_only_the_opened_owned_child(self):
        child=subprocess.Popen(['sleep','60'])
        try:
            fd=_pidfd_open(child.pid)
            try:_pidfd_signal(fd,signal.SIGTERM);self.assertEqual(child.wait(timeout=5),-signal.SIGTERM)
            finally:os.close(fd)
        finally:
            if child.poll() is None:child.kill();child.wait()
    def test_worker_failure_reaches_pending_and_future_submissions(self):
        pool=ProcessRollouts.__new__(ProcessRollouts);pool.closed=False;pool.fatal_error=None
        pool.results=Queue();pool.hidden={};pool.generators={};pool.owner_fds={};pool.pending={3:Future()};pool.processes=[]
        pool.results.put(('worker_error',0,'native worker failed'));pool.results.put(None)
        pool._collect()
        with self.assertRaisesRegex(RuntimeError,'native worker failed'):pool.pending[3].result()
        with self.assertRaisesRegex(RuntimeError,'native worker failed'):pool.submit({}, {}, {},version=0,layout_id='x')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_batched_private_rng_matches_scalar_actions_and_stream_states(self):
        from copy import deepcopy
        torch.set_num_threads(1);torch.manual_seed(171);torch.backends.cudnn.allow_tf32=False
        s,p=make_task()
        obs=SpatialObserver(s,p).build(dict(step=0,ended=False,destruction=0,inventory=[dict(data=4000000,count=6,level=1)]),
            dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
        wait_only=deepcopy(obs);wait_only['resources']=wait_only['resources'][:1]
        observations=[obs,wait_only,deepcopy(obs)]
        for recurrent in (False,True):
            policy=SharedSpatialPolicy(recurrent=recurrent).cuda().combat
            states=[];generators=[];scalar_hidden=[None]*3;batch_hidden=[None]*3
            for seed in (71,93,117):
                torch.cuda.manual_seed(seed);state=torch.cuda.get_rng_state();states.append(state)
                generators.append(torch.Generator(device=policy.device).set_state(state))
            for _ in range(6):
                expected=[]
                for i,observation in enumerate(observations):
                    torch.cuda.set_rng_state(states[i]);row=policy.act(observation,scalar_hidden[i])
                    states[i]=torch.cuda.get_rng_state();scalar_hidden[i]=row[3];expected.append(row)
                global_before=torch.cuda.get_rng_state()
                actual=policy.act_batch(observations,batch_hidden,generators=generators)
                self.assertTrue(torch.equal(global_before,torch.cuda.get_rng_state()))
                for i,(row,reference) in enumerate(zip(actual,expected)):
                    self.assertEqual(row[0],reference[0]);self.assertAlmostEqual(row[1],reference[1],places=4)
                    self.assertTrue(torch.equal(states[i],generators[i].get_state()))
                    torch.testing.assert_close(row[3],reference[3],atol=2e-5,rtol=2e-4)
                    batch_hidden[i]=row[3]

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_recurrent_state_stays_on_gpu_and_is_independent_per_episode(self):
        torch.set_num_threads(1);torch.manual_seed(73);torch.backends.cudnn.allow_tf32=False
        policy=SharedSpatialPolicy(recurrent=True).cuda().combat;s,p=make_task()
        obs=SpatialObserver(s,p).build(dict(step=0,ended=False,destruction=0,inventory=[dict(data=4000000,count=6,level=1)]),
            dict(observation_step=0,entities=[],deployment_mask=[1]*2500))
        pool=ProcessRollouts.__new__(ProcessRollouts);pool.model=policy;pool.max_batch=8;pool.wait_seconds=.002
        pool.requests=Queue();pool.responses=[Queue(),Queue()];pool.hidden={};pool.generators={};pool.pending={};pool.fatal_error=None
        pool.calls=pool.batches=pool.max_observed_batch=0;pool.inference_seconds=0.
        pool.packed_trajectories=False
        pool.inference_models=[policy];pool.inference_executor=None
        pool.device_for_episode={71:0,99:0};pool.device_calls=[0]
        thread=Thread(target=pool._infer,daemon=True);thread.start()
        try:
            previous=None
            for _ in range(2):
                expected=policy.act(obs,previous,greedy=True)
                pool.requests.put((0,71,obs,True));reply=pool.responses[0].get(timeout=10)
                self.assertEqual(reply[0],'ok');self.assertEqual(reply[1],expected[0]);self.assertAlmostEqual(reply[2],expected[1],places=4)
                torch.testing.assert_close(pool.hidden[71],expected[3],atol=2e-5,rtol=2e-4);previous=expected[3]
            expected=policy.act(obs,None,greedy=True)
            pool.requests.put((1,99,obs,True));reply=pool.responses[1].get(timeout=10)
            self.assertEqual(reply[1],expected[0]);torch.testing.assert_close(pool.hidden[99],expected[3],atol=2e-5,rtol=2e-4)
        finally:pool.requests.put(None);thread.join(timeout=10)

if __name__=='__main__':unittest.main()
