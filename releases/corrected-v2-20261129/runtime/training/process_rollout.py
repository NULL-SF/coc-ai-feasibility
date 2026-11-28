"""CPU processes collect frozen-policy trajectories; one GPU actor batches requests."""
from concurrent.futures import Future, ThreadPoolExecutor
import multiprocessing as mp
from queue import Empty
import os,signal,threading,time,traceback,ctypes,platform
import torch
from coc_battle import HeadlessBattle
from coc_battle.unified_actions import PROTOCOL as UNIFIED_PROTOCOL
from tools.host_bionic_service import HostBionicService
from .layout_rollout import episode
from .observation_transport import inference_observation,EpisodeObservationTransport


# This pinned backend runs x86-64 Linux. These syscall numbers come from the
# host's asm/unistd_64.h; its Python/glibc build predates the pidfd wrappers.
_libc=ctypes.CDLL(None,use_errno=True);_libc.syscall.restype=ctypes.c_long

def _pidfd_open(pid):
    if platform.machine() not in ('x86_64','amd64'):raise RuntimeError('Unsupported host CPU for pidfd ABI')
    result=_libc.syscall(ctypes.c_long(434),ctypes.c_int(pid),ctypes.c_uint(0))
    if result<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
    return result

def _pidfd_signal(fd,sig):
    result=_libc.syscall(ctypes.c_long(424),ctypes.c_int(fd),ctypes.c_int(sig),ctypes.c_void_p(),ctypes.c_uint(0))
    if result<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))


def _worker(index,tasks,requests,responses,results,stop,packed_observations=False,packed_trajectories=False,precompute_tactical_context=False,delta_transport=False,direct_delta=False,compact_transport=False):
    class Actor:
        task_id=None
        observation_serial=0
        packed=packed_observations
        transport=EpisodeObservationTransport()
        def act(self,observation,hidden=None,*,greedy=False):
            if stop.is_set():raise InterruptedError('Rollout pool closing')
            direct=delta_transport and direct_delta and self.packed and 'typed_entities' in observation
            if direct:payload=self.transport.prepare_direct_delta(observation,self.delta_encoder)
            else:payload=(self.transport.prepare(observation) if packed_trajectories else inference_observation(observation)) if self.packed else observation
            if packed_trajectories and payload.get('typed_entities',{}).get('schema')=='coc-entity-set-battle-v2' and not delta_transport:
                # The actor already receives this immutable snapshot. Return only
                # its token in the final trajectory instead of transmitting it twice.
                payload['_actor_replay_token']=self.observation_serial
                self.observation_serial+=1
            if precompute_tactical_context:
                from .tactical_context import resource_context
                observation['tactical_context_features']=resource_context(payload)
                payload['tactical_context_features']=observation['tactical_context_features']
            if delta_transport and not direct and 'typed_entities' in payload:
                payload=dict(payload,typed_entities=self.delta_encoder.encode(payload['typed_entities']))
            if compact_transport:
                from .observation_transport import compact_typed_inference
                payload=compact_typed_inference(payload)
            requests.put((index,self.task_id,payload,greedy))
            while True:
                try:reply=responses.get(timeout=.5);break
                except Empty:
                    if stop.is_set():raise InterruptedError('Rollout pool closing')
            if reply[0]=='error':raise RuntimeError(reply[1])
            # Actual recurrent tensors remain in the centralized GPU actor.
            action,lp,value=reply[1:];return action,lp,value,True
    actor=Actor()
    try:
        with HostBionicService() as service:
            results.put(('owners',index,[service.server_pid]))
            service.on_component=lambda pid:results.put(('owners',index,[pid]))
            with HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True,max_resident_episodes=96) as env:
                while not stop.is_set():
                    try:task=tasks.get(timeout=.5)
                    except Empty:continue
                    if task is None:break
                    ident,scenario,profile,plan,kwargs=task;actor.task_id=ident;actor.observation_serial=0
                    if delta_transport:
                        from .typed_delta_transport import DeltaEncoder,RawDeltaEncoder
                        actor.delta_encoder=RawDeltaEncoder() if direct_delta else DeltaEncoder()
                    actor.packed=kwargs.pop('packed_inference_observations',packed_observations)
                    # Register new owned native PIDs before the first action.
                    original_reset=env.reset
                    def reset(*args,**kw):
                        result=original_reset(*args,**kw);results.put(('owners',index,[env.pid]));return result
                    env.reset=reset
                    try:
                        value=episode(env,scenario,profile,plan,actor,**kwargs)
                        if packed_trajectories:
                            # PPO already consumes these float32 numeric entity
                            # arrays. Pack in the worker, before the IPC/pickle
                            # boundary, instead of rebuilding thousands of
                            # entity dictionaries in the central actor process.
                            for step in value[1]:
                                step['observation']=actor.transport.consume(step['observation'])
                                if '_actor_replay_token' in step['observation']:
                                    step['observation']={'_actor_replay_token':step['observation']['_actor_replay_token']}
                        results.put(('result',ident,value))
                    except BaseException:
                        results.put(('error',ident,traceback.format_exc()))
                    finally:
                        actor.transport.clear()
                        if delta_transport:actor.delta_encoder=None
                        env.reset=original_reset
    except BaseException:
        results.put(('worker_error',index,traceback.format_exc()))


class ProcessRollouts:
    def __init__(self,model,primary_env,*,workers=8,max_batch=32,wait_seconds=.005,packed_observations=False,packed_trajectories=False,precompute_tactical_context=False,delta_transport=False,direct_delta=False,compact_transport=False,inference_models=None,worker_target=None):
        if compact_transport and (not direct_delta or not delta_transport or not packed_observations or precompute_tactical_context):raise ValueError('Compact transport requires direct typed input without tactical context')
        if primary_env.backend!='host-bionic':raise ValueError('Process sampling requires the verified host backend')
        self.packed_trajectories=packed_trajectories
        self.delta_transport=delta_transport;self.delta_decoders={}
        self.model=model;self.workers=workers;self.max_batch=max_batch;self.wait_seconds=wait_seconds
        self.inference_models=list(inference_models or [model])
        if self.inference_models[0] is not model:raise ValueError('First inference model must be the primary model')
        if len(self.inference_models)>1 and any(m.recurrent for m in self.inference_models):raise ValueError('Multi-device inference requires feedforward policies')
        self.inference_executor=ThreadPoolExecutor(max_workers=len(self.inference_models)) if len(self.inference_models)>1 else None
        self.device_calls=[0]*len(self.inference_models)
        context=mp.get_context('spawn');self.stop=context.Event()
        self.tasks=context.Queue();self.requests=context.Queue();self.results=context.Queue()
        self.responses=[context.Queue() for _ in range(workers)]
        self.pending={};self.hidden={};self.generators={};self.device_for_episode={};self.owner_fds={};self.serial=0;self.closed=False;self.fatal_error=None
        self.replay_observations={};self.replay_nodes={}
        self.calls=0;self.batches=0;self.max_observed_batch=0;self.inference_seconds=0.
        self.replay_snapshots_reused=0
        self.actor=self
        self.processes=[context.Process(target=worker_target or _worker,args=(i,self.tasks,self.requests,self.responses[i],self.results,self.stop,packed_observations,packed_trajectories,precompute_tactical_context,delta_transport,direct_delta,compact_transport),daemon=True) for i in range(workers)]
        self.inference_thread=threading.Thread(target=self._infer,name='process-batched-policy',daemon=True)
        self.collector=threading.Thread(target=self._collect,name='process-rollout-results',daemon=True)
        self.inference_thread.start();self.collector.start()
        for process in self.processes:process.start()
    def submit(self,scenario,profile,plan,*,version,layout_id,label='train',inference_rng_state=None,packed_inference_observations=None,reward_mode="terminal",greedy=False,device_index=None):
        if self.closed:raise RuntimeError('Rollout pool is closed')
        if self.fatal_error:raise RuntimeError(self.fatal_error)
        ident=self.serial;self.serial+=1;future=Future();self.pending[ident]=future
        self.device_for_episode[ident]=ident%len(self.inference_models) if device_index is None else device_index%len(self.inference_models)
        if inference_rng_state is not None:
            model=self.inference_models[self.device_for_episode[ident]]
            self.generators[ident]=torch.Generator(device=model.device).set_state(inference_rng_state)
        kwargs=dict(version=version,layout_id=layout_id,label=label,reward_mode=reward_mode,greedy=greedy)
        if packed_inference_observations is not None:kwargs['packed_inference_observations']=packed_inference_observations
        self.tasks.put((ident,scenario,profile,plan,kwargs))
        return future
    def _infer(self):
        try:self._infer_loop()
        except BaseException:self._fail(traceback.format_exc())
    def _fail(self,error):
        self.fatal_error=error
        for future in list(self.pending.values()):
            if not future.done():future.set_exception(RuntimeError(error))
    def _infer_loop(self):
        while True:
            first=self.requests.get()
            if first is None:return
            batch=[first];closing=False;deadline=time.monotonic()+self.wait_seconds
            while len(batch)<self.max_batch:
                # Drain requests already queued even when unpickling a previous
                # payload consumed the wait budget. The deadline limits waiting
                # for NEW arrivals, not the number of ready environments.
                try:request=self.requests.get_nowait()
                except Empty:
                    remaining=deadline-time.monotonic()
                    if remaining<=0:break
                    try:request=self.requests.get(timeout=remaining)
                    except Empty:break
                if request is None:closing=True;break
                batch.append(request)
            began=time.perf_counter()
            try:
                if getattr(self,'delta_transport',False):
                    from .typed_delta_transport import DeltaDecoder
                    decoded=[]
                    for index,ident,payload,greedy in batch:
                        typed=payload.get('typed_entities')
                        if typed is not None and typed.get('delta_nodes')==1:
                            decoder=self.delta_decoders.setdefault(ident,DeltaDecoder())
                            payload=dict(payload,typed_entities=decoder.decode(typed))
                        decoded.append((index,ident,payload,greedy))
                    batch=decoded
                if self.packed_trajectories:
                    from .typed_entity_tensorizer import replay_payload
                    retained=[]
                    for index,ident,payload,greedy in batch:
                        if '_actor_replay_token' in payload:
                            payload=dict(payload)
                            token=payload.pop('_actor_replay_token')
                            if payload.get('protocol')==UNIFIED_PROTOCOL:
                                from .unified_transport import restore
                                payload=restore(payload,self.replay_nodes.setdefault(ident,{}))
                            else:payload['typed_entities']=replay_payload(payload['typed_entities'],self.replay_nodes.setdefault(ident,{}))
                            self.replay_observations.setdefault(ident,{})[token]=payload
                        retained.append((index,ident,payload,greedy))
                    batch=retained
                for greedy in (False,True):
                    group=[r for r in batch if r[3]==greedy]
                    if not group:continue
                    def infer(model,subset):
                        generators=[self.generators.get(r[1]) for r in subset]
                        kwargs={'generators':generators} if any(g is not None for g in generators) else {}
                        with torch.cuda.device(model.device) if model.device.type=='cuda' else __import__('contextlib').nullcontext():
                            return model.act_batch([r[2] for r in subset],[self.hidden.get(r[1]) for r in subset],greedy=greedy,**kwargs)
                    shards=[[r for r in group if self.device_for_episode[r[1]]==i] for i in range(len(self.inference_models))]
                    for i,subset in enumerate(shards):self.device_calls[i]+=len(subset)
                    jobs=[(model,subset) for model,subset in zip(self.inference_models,shards) if subset]
                    outputs=([self.inference_executor.submit(infer,model,subset) for model,subset in jobs] if self.inference_executor else [infer(model,subset) for model,subset in jobs])
                    for (_,subset),output in zip(jobs,outputs):
                        for request,(action,lp,value,hidden) in zip(subset,output.result() if self.inference_executor else output):
                            self.hidden[request[1]]=hidden
                            self.responses[request[0]].put(('ok',action,lp,value))
                self.calls+=len(batch);self.batches+=1;self.max_observed_batch=max(self.max_observed_batch,len(batch))
                self.inference_seconds+=time.perf_counter()-began
            except BaseException:
                error=traceback.format_exc()
                for request in batch:self.responses[request[0]].put(('error',error))
            if closing:return
    def _collect(self):
        try:self._collect_loop()
        except BaseException:self._fail(traceback.format_exc())
    def _collect_loop(self):
        while True:
            try:message=self.results.get(timeout=1.)
            except Empty:
                if not self.closed:
                    dead=[p.pid for p in self.processes if p.pid is not None and p.exitcode is not None]
                    if dead:
                        self.fatal_error=f'Rollout processes exited unexpectedly: {dead}'
                        for future in list(self.pending.values()):
                            if not future.done():future.set_exception(RuntimeError(self.fatal_error))
                continue
            if message is None:return
            kind,ident,value=message
            if kind=='owners':
                for pid in value:
                    if pid not in self.owner_fds:
                        try:self.owner_fds[pid]=_pidfd_open(pid)
                        except ProcessLookupError:pass
                continue
            if kind=='worker_error':
                self.fatal_error=value
                for future in list(self.pending.values()):
                    if not future.done():future.set_exception(RuntimeError(value))
                continue
            self.delta_decoders.pop(ident,None)
            snapshots=self.replay_observations.pop(ident,{})
            self.replay_nodes.pop(ident,None)
            if kind=='result':
                for step in value[1]:
                    obs=step['observation']
                    if '_actor_replay_token' in obs:
                        step['observation']=snapshots[obs['_actor_replay_token']]
                        self.replay_snapshots_reused+=1
            self.hidden.pop(ident,None);self.generators.pop(ident,None);self.device_for_episode.pop(ident,None);future=self.pending.pop(ident,None)
            if future is None or future.done():continue
            if kind=='result':future.set_result(value)
            else:future.set_exception(RuntimeError(value))
    def stats(self):
        return dict(inference_requests=self.calls,inference_batches=self.batches,
            mean_inference_batch=self.calls/max(1,self.batches),max_inference_batch=self.max_observed_batch,
            inference_seconds=self.inference_seconds,worker_processes=self.workers,packed_trajectories=self.packed_trajectories,
            replay_snapshots_reused=self.replay_snapshots_reused,
            inference_device_requests=dict(zip((str(m.device) for m in self.inference_models),self.device_calls)))
    def close(self):
        if self.closed:return
        self.closed=True;self.stop.set()
        deadline=time.monotonic()+45
        for process in self.processes:process.join(timeout=max(0,deadline-time.monotonic()))
        for process in self.processes:
            if process.is_alive():process.terminate();process.join(timeout=5)
        self.requests.put(None);self.results.put(None)
        self.inference_thread.join(timeout=15);self.collector.join(timeout=15)
        if self.inference_executor:self.inference_executor.shutdown(wait=True)
        # PID file descriptors identify owned native processes even after PID reuse.
        for fd in list(self.owner_fds.values()):
            try:_pidfd_signal(fd,signal.SIGTERM)
            except ProcessLookupError:pass
            finally:os.close(fd)
        self.owner_fds.clear()
        self.replay_observations.clear();self.replay_nodes.clear()
        for future in list(self.pending.values()):
            if not future.done():future.cancel()
        for queue in [self.tasks,self.requests,self.results,*self.responses]:
            queue.cancel_join_thread();queue.close()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
