"""Persistent native CPU workers and batched unified GPU actors.

No original engine is started/reset for drafting. The worker opens its owned
native runtime lazily only after the draft's explicit start_attack action.
"""
from contextlib import ExitStack
from queue import Empty
from types import SimpleNamespace
import traceback
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from .process_rollout import ProcessRollouts
from .unified_rollout import episode
from .unified_transport import prepare


def _worker(index,tasks,requests,responses,results,stop,*unused):
    torch.set_num_threads(1)
    class Actor:
        def act(self,o,hidden=None,*,greedy=False,generator=None):
            if stop.is_set():raise InterruptedError('Unified rollout pool closing')
            serial=self.serial;self.serial+=1
            payload=prepare(o,self.cache,wire=True);payload['_actor_replay_token']=serial
            self.last=(o,serial);requests.put((index,self.ident,payload,greedy))
            while not stop.is_set():
                try:reply=responses.get(timeout=.5);break
                except Empty:continue
            else:raise InterruptedError('Unified rollout pool closing')
            if reply[0]=='error':raise RuntimeError(reply[1])
            return reply[1],reply[2],reply[3],None
        def replay_observation(self,o):
            if self.last[0] is not o:raise ValueError('Actor snapshot identity mismatch')
            token=self.last[1];self.last=None
            return {'_actor_replay_token':token}
    actor=Actor()
    try:
        with ExitStack() as stack:
            owned=[None]
            def native_env():
                if owned[0] is None:
                    service=stack.enter_context(HostBionicService())
                    results.put(('owners',index,[service.server_pid]))
                    service.on_component=lambda pid:results.put(('owners',index,[pid]))
                    owned[0]=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True,max_resident_episodes=96))
                return owned[0]
            while not stop.is_set():
                try:task=tasks.get(timeout=.5)
                except Empty:continue
                if task is None:break
                ident,scenario,profile,_,kw=task;actor.ident=ident;actor.serial=0;actor.cache={};actor.last=None
                try:
                    value=episode(native_env,scenario,profile,actor,version=kw['version'],layout_id=kw['layout_id'],greedy=kw['greedy'])
                    steps=value.pop('steps');results.put(('result',ident,(value,steps)))
                except BaseException:results.put(('error',ident,traceback.format_exc()))
                finally:actor.cache.clear();actor.last=None
    except BaseException:results.put(('worker_error',index,traceback.format_exc()))


class UnifiedProcessRollouts(ProcessRollouts):
    def __init__(self,model,*,workers=32,max_batch=32,wait_seconds=.003,inference_models=None):
        super().__init__(model,SimpleNamespace(backend='host-bionic'),workers=workers,max_batch=max_batch,wait_seconds=wait_seconds,
                         packed_trajectories=True,inference_models=inference_models,worker_target=_worker)

    def submit_episode(self,scenario,profile,*,version,layout_id,seed,device_index=0,greedy=False):
        device=self.inference_models[device_index%len(self.inference_models)].device
        rng=torch.Generator(device=device).manual_seed(seed).get_state()
        future=super().submit(scenario,profile,None,version=version,layout_id=layout_id,inference_rng_state=rng,device_index=device_index,greedy=greedy)
        future.unified_seed=seed
        return future

    @staticmethod
    def episode_result(future,timeout=900):
        value,steps=future.result(timeout=timeout);value['steps']=steps;value['inference_seed']=future.unified_seed;return value
