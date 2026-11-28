"""Persistent per-device replay processes; primary owns Adam and checkpoints.

Only raw input records cross the process boundary once per batch. Parameters
and summed gradients use Torch's tensor IPC; each epoch uses fresh parameters.
"""
from concurrent.futures import ProcessPoolExecutor
import torch
import torch.multiprocessing as mp

_learner=None
_records=None
_outstanding=None
_cyclic_gc=None


def _initialize(manifest,device,arguments,runtime=None):
    global _learner,_cyclic_gc
    from .unified_policy import policy_from_manifest
    from .unified_learner import UnifiedGRPOLearner
    torch.set_num_threads(1)
    if torch.device(device).type=='cuda':torch.cuda.set_device(device)
    runtime=runtime or {}
    torch.set_float32_matmul_precision(runtime.get('matmul_precision','highest'))
    torch.backends.cuda.matmul.allow_tf32=runtime.get('matmul_tf32',False)
    torch.backends.cudnn.allow_tf32=runtime.get('cudnn_tf32',True)
    model=policy_from_manifest(manifest).to(device=device,dtype=runtime.get('dtype',torch.float32))
    model.train(runtime.get('training',True))
    model.compute_precision=runtime.get('compute_precision','fp32')
    for name,value in runtime.get('batching',{}).items():setattr(model,name,value)
    limit=runtime.get('microbatch_limits',{}).get(str(model.device))
    if limit is not None:model._oom_replay_limit=limit
    _learner=UnifiedGRPOLearner(model,devices=[device],**arguments)
    from .batch_gc import BatchGarbageCollector
    _cyclic_gc=BatchGarbageCollector()
    _cyclic_gc.__enter__()


def _replay(weights,records,epoch):
    global _records,_outstanding
    model=_learner.model
    if records is not None:
        _records=records;model.begin_training_inputs()
    if _records is None:raise RuntimeError('Remote replay has no batch')
    with torch.no_grad():
        local=weights.to(model.device);offset=0;views=[];parameters=list(model.parameters())
        for p in parameters:
            views.append(local[offset:offset+p.numel()].view_as(p));offset+=p.numel()
        torch._foreach_copy_(parameters,views)
    metrics=_learner._shard(model,_records,epoch)
    present=[p.grad is not None for p in parameters]
    _outstanding=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in parameters])
    return dict(metrics=metrics,present=present,gradient=_outstanding)


def _finish():
    global _records,_outstanding
    stats=_learner.model.end_training_inputs() if _records is not None else {}
    _records=None;_outstanding=None
    if _cyclic_gc is not None:stats['cyclic_gc']=_cyclic_gc.collect()
    return stats


class RemoteLearners:
    def __init__(self,model,devices,*,window,clip,entropy):
        arguments=dict(window=window,clip=clip,entropy=entropy)
        runtime=dict(dtype=next(model.parameters()).dtype,training=model.training,compute_precision=getattr(model,'compute_precision','fp32'),
                     microbatch_limits=getattr(model,'learner_microbatch_limits',{}),
                     matmul_precision=torch.get_float32_matmul_precision(),
                     matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
                     batching={k:getattr(model,k) for k in ('replay_batch_limit','replay_token_budget','batch_limit','attention_token_budget') if hasattr(model,k)})
        self.workers=[ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context('spawn'),
                       initializer=_initialize,initargs=(model.checkpoint_manifest(),str(device),arguments,runtime)) for device in devices]

    def submit(self,model,records,epoch):
        with torch.no_grad():weights=torch.nn.utils.parameters_to_vector(model.parameters())
        # Keep the exported CUDA allocation alive until all replies have arrived.
        self.weights=weights
        return [worker.submit(_replay,weights,rows if epoch==0 else None,epoch) for worker,rows in zip(self.workers,records)]

    def finish(self):
        jobs=[worker.submit(_finish) for worker in self.workers]
        result=[job.result() for job in jobs];self.weights=None
        return result

    def close(self):
        for worker in self.workers:worker.shutdown(wait=True,cancel_futures=True)
