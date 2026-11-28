"""Frozen-policy environment pool with centralized, dynamically batched inference."""
from concurrent.futures import Future,ThreadPoolExecutor
from queue import Queue,Empty
from threading import Thread,Lock,local
import time
import torch
from coc_battle import HeadlessBattle
from .layout_rollout import episode


class BatchedActor:
    def __init__(self,model,*,max_batch=32,wait_seconds=.002):
        self.model=model;self.max_batch=max_batch;self.wait_seconds=wait_seconds
        self.queue=Queue();self.calls=0;self.batches=0;self.max_observed_batch=0;self.inference_seconds=0.
        self.thread=Thread(target=self._serve,name='batched-policy',daemon=True);self.thread.start()
    def act(self,observation,hidden=None,*,greedy=False):
        future=Future();self.queue.put((observation,hidden,greedy,future));return future.result(timeout=300)
    def _serve(self):
        while True:
            first=self.queue.get()
            if first is None:return
            requests=[first];deadline=time.monotonic()+self.wait_seconds
            while len(requests)<self.max_batch:
                remaining=deadline-time.monotonic()
                if remaining<=0:break
                try:requests.append(self.queue.get(timeout=remaining))
                except Empty:break
            # Acting is read-only; updates start only after all rollouts finish.
            began=time.perf_counter()
            try:
                for greedy in (False,True):
                    group=[r for r in requests if r[2]==greedy]
                    if not group:continue
                    outputs=self.model.act_batch([r[0] for r in group],[r[1] for r in group],greedy=greedy)
                    for request,output in zip(group,outputs):request[3].set_result(output)
                self.calls+=len(requests);self.batches+=1;self.max_observed_batch=max(self.max_observed_batch,len(requests))
                self.inference_seconds+=time.perf_counter()-began
            except BaseException as exc:
                for request in requests:
                    if not request[3].done():request[3].set_exception(exc)
    def close(self):
        self.queue.put(None);self.thread.join(timeout=30)
        if self.thread.is_alive():raise RuntimeError('Policy inference thread did not close')
    def stats(self):
        return dict(inference_requests=self.calls,inference_batches=self.batches,
            mean_inference_batch=self.calls/max(1,self.batches),max_inference_batch=self.max_observed_batch,
            inference_seconds=self.inference_seconds)


class ParallelRollouts:
    def __init__(self,model,primary_env,*,workers=2,max_batch=32,wait_seconds=.002):
        if workers<1:raise ValueError('At least one rollout worker required')
        self.actor=BatchedActor(model,max_batch=max_batch,wait_seconds=wait_seconds)
        self.executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='native-rollout')
        self.primary_env=primary_env;self.environments=[];self.lock=Lock();self.local=local();self.workers=workers
    def _environment(self):
        if not hasattr(self.local,'env'):
            with self.lock:
                env=self.primary_env if not self.environments else HeadlessBattle(self.primary_env.serial,frida_address=self.primary_env.frida_address,backend=self.primary_env.backend,host_service=self.primary_env.host_service,device=self.primary_env.compute_policy.get('device','auto'),policy_observer=True,reuse_runtime=True,max_resident_episodes=96)
                self.environments.append(env);self.local.env=env
        return self.local.env
    def submit(self,scenario,profile,plan,*,version,layout_id,label='train',reward_mode='terminal'):
        return self.executor.submit(episode,self._environment_proxy(),scenario,profile,plan,self.actor,
            version=version,layout_id=layout_id,label=label,reward_mode=reward_mode)
    def _environment_proxy(self):
        # Resolve the worker-local native environment inside the worker, never
        # on the submitting thread. Each instance has exactly one caller.
        pool=self
        class Proxy:
            def __getattr__(self,name):return getattr(pool._environment(),name)
        return Proxy()
    def close(self):
        self.executor.shutdown(wait=True,cancel_futures=True)
        self.actor.close()
        for env in self.environments:
            if env is not self.primary_env:env.close()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
