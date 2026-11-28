"""GRPO over complete structured actions; episode/phase balanced, no critic."""
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import time
import math
import random
import torch
from .group_relative import group_advantages
from .unified_policy import UnifiedAttackPolicy,UnifiedPolicyConfig


def check_replay_consistency(delta,precision,clip):
    """Bound both isolated BF16 rounding and distribution-wide drift.

    This never adjusts behavior log probabilities or the PPO objective.
    """
    error=float(delta.abs().max())
    exact=delta.double()
    numerical_kl=float((torch.expm1(exact)-exact).mean())
    bf16=precision=='bf16'
    tolerance=math.log1p(clip*.25) if bf16 else 1e-3
    kl_limit=.5*(clip*.05)**2 if bf16 else math.inf
    if not math.isfinite(error) or not math.isfinite(numerical_kl) or error>tolerance or numerical_kl>kl_limit:
        raise RuntimeError(f'Sampling/replay probability mismatch: {error} (limit {tolerance}; mean numerical KL {numerical_kl}, limit {kl_limit})')
    outliers=int((delta.abs()>math.log1p(clip*.1)).sum()) if bf16 else 0
    return error,numerical_kl,outliers


class UnifiedGRPOLearner:
    def __init__(self,model,*,learning_rate=6e-5,backbone_learning_rate=2e-5,epochs=4,clip=.2,entropy=.003,target_kl=.03,devices=None,window=64,execution='threads',microbatch_limits=None):
        self.window=window
        if type(window) is not int or window<1:raise ValueError("Invalid replay compute window")
        self.model=model;self.version=0;self.total_optimizer_steps=0;self.epochs=epochs;self.clip=clip;self.entropy=entropy;self.target_kl=target_kl
        shared=list(model.backbone.parameters());shared_ids={id(p) for p in shared}
        actor=[p for p in model.parameters() if id(p) not in shared_ids]
        self.optimizer=torch.optim.Adam([dict(params=shared,lr=backbone_learning_rate),dict(params=actor,lr=learning_rate)])
        ids=[id(p) for group in self.optimizer.param_groups for p in group['params']]
        if len(ids)!=len(set(ids)) or set(ids)!={id(p) for p in model.parameters()}:raise ValueError('Optimizer parameter ownership')
        devices=devices or [str(model.device)]
        microbatch_limits=microbatch_limits or {}
        if any(type(n) is not int or n<1 for n in microbatch_limits.values()):raise ValueError('Positive per-device microbatch limits required')
        if set(microbatch_limits)-{str(torch.device(d)) for d in devices}:raise ValueError('Microbatch limit refers to unused learner device')
        model.learner_microbatch_limits=dict(microbatch_limits)
        if torch.device(devices[0])!=model.device:raise ValueError('First learner device must own the primary model')
        if execution not in ('threads','processes'):raise ValueError('Unknown learner execution')
        self.execution=execution;self.shard_count=len(devices);self.remote=None
        self.replicas=[model]+([deepcopy(model).to(d) for d in devices[1:]] if execution=='threads' else [])
        for replica in self.replicas:
            limit=microbatch_limits.get(str(replica.device))
            if limit is not None:replica._oom_replay_limit=limit
        if execution=='processes' and len(devices)>1:
            from .unified_parallel_learner import RemoteLearners
            self.remote=RemoteLearners(model,devices[1:],window=window,clip=clip,entropy=entropy)

    def close(self):
        if self.remote is not None:self.remote.close()

    @staticmethod
    def normalize_groups(episodes,group_size):
        if group_size<2 or len(episodes)%group_size:raise ValueError('Incomplete GRPO groups')
        diagnostics=[]
        for i in range(0,len(episodes),group_size):
            group=episodes[i:i+group_size]
            if len({e['layout_id'] for e in group})!=1:raise ValueError('Group mixes different layouts')
            values,d=group_advantages([e['score'] for e in group]);diagnostics.append(d)
            for e,v in zip(group,values):e['group_advantage']=v
        return diagnostics

    @staticmethod
    @torch.no_grad()
    def synchronize(source,replicas):
        vector=torch.nn.utils.parameters_to_vector(source.parameters())
        for replica in replicas:
            local=vector.to(replica.device);offset=0;views=[];params=list(replica.parameters())
            for p in params:views.append(local[offset:offset+p.numel()].view_as(p));offset+=p.numel()
            torch._foreach_copy_(params,views)

    def _shard(self,model,records,epoch):
        # A failed backward may already have accumulated partial gradients.
        # Replay the WHOLE shard at the same weights before any Adam step.
        retries=0
        while True:
            try:
                result=self._shard_once(model,records,epoch)
                result.update(oom_retries=retries,microbatch_size=getattr(model,'_replay_attempt_max',0))
                return result
            except torch.cuda.OutOfMemoryError:
                model.zero_grad(set_to_none=True)
                previous=getattr(model,'_replay_attempt_max',1)
                if previous<=1:raise
                model._oom_replay_limit=max(1,previous//2)
                retries+=1
            # Leave the exception scope first so traceback-held graphs die.
            import gc
            model.end_training_inputs();model.begin_training_inputs()
            gc.collect()
            if model.device.type=='cuda':
                with torch.cuda.device(model.device):torch.cuda.empty_cache()
            print(f'Replay OOM on {model.device}: retry entire shard with microbatch <= {model._oom_replay_limit}; weights and sample weights unchanged',flush=True)

    def _shard_once(self,model,records,epoch):
        context=torch.cuda.device(model.device) if model.device.type=='cuda' else nullcontext()
        with context:
            model.zero_grad(set_to_none=True);metrics=[]
            windows=[]
            for start in range(0,len(records),self.window):
                block=records[start:start+self.window]
                if hasattr(model,'batch_slices'):
                    windows.extend(block[a:b] for a,b in model.batch_slices([r[0]['observation'] for r in block],training=True))
                else:windows.append(block)
            limit=getattr(model,'_oom_replay_limit',self.window)
            windows=[window[start:start+limit] for window in windows for start in range(0,len(window),limit)]
            model._replay_attempt_max=max(map(len,windows),default=0)
            for window in windows:
                lp,_,ent=model.evaluate_batch([r[0]['observation'] for r in window],[r[0]['action'] for r in window])
                key=tuple(id(r[0]) for r in window)
                old=model.input_tensor(('old',key),[r[0]['log_prob'] for r in window],lp.dtype)
                adv=model.input_tensor(('adv',key),[r[1] for r in window],lp.dtype)
                weight=model.input_tensor(('weight',key),[r[2] for r in window],lp.dtype)
                delta=lp-old;ratio=delta.exp()
                pl=-torch.minimum(ratio*adv,ratio.clamp(1-self.clip,1+self.clip)*adv)
                loss=((pl-self.entropy*ent)*weight).sum();loss.backward()
                metrics.append(torch.stack((delta.detach(),(ratio-1-delta).detach(),(pl-self.entropy*ent).detach()*weight,
                                            torch.isfinite(lp).float()*torch.isfinite(ent).float()*torch.isfinite(loss).float()),1))
            if not metrics:return dict(error=0.,kl_sum=0.,count=0,loss=0.)
            data=torch.cat(metrics).cpu()
            if not bool(data[:,3].all()):raise RuntimeError('Nonfinite unified GRPO objective')
            error=numerical_kl=0.;outliers=0
            if epoch==0:
                error,numerical_kl,outliers=check_replay_consistency(data[:,0],getattr(model,'compute_precision','fp32'),self.clip)
            return dict(error=error,numerical_kl=numerical_kl,roundoff_outliers=outliers,
                        kl_sum=float(data[:,1].sum()),count=len(data),loss=float(data[:,2].sum()))

    def update(self,episodes):
        if not episodes or any(e['version']!=self.version or 'group_advantage' not in e or not e.get('steps') for e in episodes):raise ValueError('Empty/incomplete/stale GRPO batch')
        # Freeze raw input once, then reuse identical raw tensor windows across epochs.
        from .unified_transport import prepare,restore
        cache={};nodes={}
        for e in episodes:
            for s in e['steps']:
                o=s['observation'];s['observation']=restore(o,nodes) if o.get('_unified_numeric') else prepare(o,cache)
        records=[[] for _ in range(self.shard_count)]
        for i,e in enumerate(episodes):
            phases={p:[s for s in e['steps'] if s['observation']['phase']==p] for p in ('draft','battle')}
            active=sum(bool(v) for v in phases.values())
            for rows in phases.values():
                for s in rows:records[i%self.shard_count].append((s,float(e['group_advantage']),1/(len(episodes)*active*len(rows))))
        first_error=0.;first_kl=0.;roundoff_outliers=0;maximum_kl=0.;losses=[];norm=0.;updates=0;stats=[];began=time.monotonic()
        oom_retries=0;microbatch_sizes=[]
        remote_results=[];jobs=[];vectors=[];vector=None
        for m in self.replicas:m.begin_training_inputs()
        try:
            with ThreadPoolExecutor(max_workers=len(self.replicas)) as executor:
                for epoch in range(self.epochs):
                    remote_results=[]
                    if self.remote is not None:
                        jobs=self.remote.submit(self.model,records[1:],epoch)
                        primary=self._shard(self.model,records[0],epoch)
                        remote_results=[j.result() for j in jobs]
                        metrics=[primary]+[r['metrics'] for r in remote_results]
                    else:
                        self.synchronize(self.model,self.replicas[1:])
                        jobs=[executor.submit(self._shard,m,r,epoch) for m,r in zip(self.replicas,records)] if len(self.replicas)>1 else []
                        metrics=[j.result() for j in jobs] if jobs else [self._shard(self.model,records[0],epoch)]
                    first_error=max(first_error,max(r['error'] for r in metrics));count=sum(r['count'] for r in metrics)
                    oom_retries+=sum(r.get('oom_retries',0) for r in metrics)
                    microbatch_sizes=[r.get('microbatch_size',0) for r in metrics]
                    if epoch==0:
                        first_kl=sum(r.get('numerical_kl',0.)*r['count'] for r in metrics)/max(1,count)
                        roundoff_outliers=sum(r.get('roundoff_outliers',0) for r in metrics)
                    mean_kl=sum(r['kl_sum'] for r in metrics)/max(1,count);maximum_kl=max(maximum_kl,mean_kl)
                    losses.append(sum(r['loss'] for r in metrics))
                    params=[list(m.parameters()) for m in self.replicas]
                    present=[any(ps[i].grad is not None for ps in params) for i in range(len(params[0]))]
                    vectors=[torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in ps]) for ps in params]
                    if remote_results:
                        present=[used or any(r['present'][i] for r in remote_results) for i,used in enumerate(present)]
                        vectors.extend(r['gradient'] for r in remote_results)
                    total=vectors[0]
                    for vector in vectors[1:]:total=total+vector.to(self.model.device)
                    offset=0
                    for p,used in zip(params[0],present):
                        p.grad=total[offset:offset+p.numel()].view_as(p) if used else None;offset+=p.numel()
                    norm=float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),.5))
                    if not math.isfinite(norm):raise RuntimeError('Nonfinite unified gradient')
                    if epoch and self.target_kl is not None and mean_kl>self.target_kl:break
                    self.optimizer.step();updates+=1;self.total_optimizer_steps+=1
            self.version+=1
        finally:
            stats=[m.end_training_inputs() for m in self.replicas]
            if self.remote is not None:
                # Release imported CUDA handles before their producer drops
                # its retained gradient allocation and accepts another batch.
                remote_results.clear();jobs.clear();vectors.clear();vector=None
                stats.extend(self.remote.finish())
        return dict(version=self.version,optimizer_steps=updates,total_optimizer_steps=self.total_optimizer_steps,initial_replay_error=first_error,
                    initial_replay_numerical_kl=first_kl,initial_replay_roundoff_outliers=roundoff_outliers,
                    replay_oom_retries=oom_retries,replay_microbatch_sizes=microbatch_sizes,
                    mean_weighted_loss=sum(losses)/max(1,len(losses)),maximum_kl=maximum_kl,gradient_norm=norm,
                    episodes=len(episodes),decisions=sum(len(e['steps']) for e in episodes),training_input_cache=stats,seconds=time.monotonic()-began)

    def save(self,path,*,run_manifest=None):
        path=Path(path);temporary=path.with_name(path.name+'.tmp')
        torch.save(dict(manifest=self.model.checkpoint_manifest(),model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),version=self.version,total_optimizer_steps=self.total_optimizer_steps,
                        run_manifest=run_manifest,torch_rng=torch.get_rng_state(),python_rng=random.getstate(),
                        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),temporary)
        temporary.replace(path)

    def load(self,path):
        cp=torch.load(path,map_location=self.model.device,weights_only=False)
        if cp.get('manifest')!=self.model.checkpoint_manifest():raise ValueError('Incompatible unified checkpoint manifest')
        if cp.get('version',0)>0 and 'total_optimizer_steps' not in cp:raise ValueError('Checkpoint lacks exact cumulative optimizer step counter')
        self.model.load_state_dict(cp['model'],strict=True);self.optimizer.load_state_dict(cp['optimizer']);self.version=cp['version'];self.total_optimizer_steps=cp.get('total_optimizer_steps',0)
        torch.set_rng_state(cp['torch_rng'].cpu());random.setstate(cp['python_rng'])
        if cp.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([s.cpu() for s in cp['cuda_rng']])
        return cp
