"""One synchronous GRPO learner, episode shards across GPU replicas.

Every optimizer step sums gradients from all shards before updating one policy.
Rollout collection finishes before any update; replicas never collect stale data.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import math,random,time
import torch
from .shared_learner import SharedPPOLearner
from .recurrent_replay import recurrent_windows
from .models import parameter_vector

class MultiGPUGroupLearner(SharedPPOLearner):
 def __init__(self,model,*,devices,include_draft=False,**kwargs):
  self.include_draft=bool(include_draft)
  super().__init__(model,**kwargs)
  self.feedforward_window=16
  if self.advantage_method!='grpo':raise ValueError('Multi-GPU learner requires GRPO')
  self.devices=[torch.device(d) for d in devices]
  if self.devices[0]!=model.device or len(set(self.devices))!=len(self.devices):raise ValueError('Invalid primary/replica devices')
  self.replicas=[model]+[deepcopy(model).to(d) for d in self.devices[1:]]
  # deepcopy preserves the deliberately unregistered shared backbone alias.
  for replica in self.replicas:
   object.__setattr__(replica.combat,'backbone',replica.backbone)
   object.__setattr__(replica.draft,'backbone',replica.backbone)

 def _shard(self,replica,episodes,denominator):
  with torch.cuda.device(replica.device):
   replica.zero_grad(set_to_none=True)
   metrics=[]
   phases=('draft','combat') if self.include_draft else ('combat',)
   for phase in phases:
    phase_metrics=[];finite=[]
    selected=[e for e in episodes if e.get(phase)]
    if not selected:continue
    trajectories=[(e[phase],[e['group_advantage']]*len(e[phase]),[0.]*len(e[phase])) for e in selected]
    lengths={id(step):len(e[phase]) for e in selected for step in e[phase]}
    head=getattr(replica,phase)
    if head.recurrent:
     windows=recurrent_windows(head,trajectories)
    else:
     def feedforward_windows():
      records=[(step,adv,0.) for e in selected for step,adv in zip(e[phase],[e['group_advantage']]*len(e[phase]))]
      for start in range(0,len(records),self.feedforward_window):
       window=records[start:start+self.feedforward_window]
       lp,value,entropy=head.evaluate_batch([r[0]['observation'] for r in window],[r[0]['action'] for r in window])
       yield window,lp,value,entropy
     windows=feedforward_windows()
    for window,lp,_,ent in windows:
     constant_cache=getattr(self,'_loss_input_cache',None)
     constant_key=(str(replica.device),phase,tuple((id(r[0]),r[1],lengths[id(r[0])]) for r in window))
     constants=constant_cache.get(constant_key) if constant_cache is not None else None
     if constants is None:
      old=lp.new_tensor([r[0]['log_prob'] for r in window]);adv=lp.new_tensor([r[1] for r in window])
      weight=lp.new_tensor([1/lengths[id(r[0])] for r in window])
      if constant_cache is not None:constant_cache[constant_key]=(old,adv,weight)
     else:old,adv,weight=constants
     log_ratio=lp-old;ratio=log_ratio.exp()
     policy=-torch.minimum(ratio*adv,ratio.clamp(1-self.clip,1+self.clip)*adv)
     loss=((policy-self.entropy*ent)*weight).sum()/(denominator*len(phases))
     if getattr(self,'optimize_updates',True):finite.append(torch.isfinite(loss).detach())
     elif not torch.isfinite(loss):raise RuntimeError('Nonfinite multi-GPU GRPO loss')
     loss.backward()
     values=torch.stack([policy.detach(),ent.detach(),log_ratio.detach(),(ratio-1-log_ratio).detach(),((ratio-1).abs()>self.clip).float().detach()],1)
     if getattr(self,'optimize_updates',True):phase_metrics.append(values)
     else:metrics.extend((phase,*row) for row in values.cpu().tolist())
    if phase_metrics:
     if getattr(self,'optimize_constants',True):
      # One host read contains both the finite flag and every decision metric.
      exported=torch.cat((torch.stack(finite).all().float().reshape(1),torch.cat(phase_metrics).flatten())).cpu()
      if not bool(exported[0]):raise RuntimeError('Nonfinite multi-GPU GRPO loss')
      metrics.extend((phase,*row) for row in exported[1:].reshape(-1,5).tolist())
     else:
      if finite and not bool(torch.stack(finite).all()):raise RuntimeError('Nonfinite multi-GPU GRPO loss')
      metrics.extend((phase,*row) for row in torch.cat(phase_metrics).cpu().tolist())
   return metrics

 def update(self,episodes):
  encoders=[replica.backbone for replica in self.replicas if hasattr(replica.backbone,'begin_training_inputs')]
  enabled=getattr(self,'cache_training_inputs',True)
  self._loss_input_cache={} if getattr(self,'optimize_constants',True) else None
  if enabled:
   for encoder in encoders:encoder.begin_training_inputs()
  try:
   stats=self._update(episodes)
  finally:
   self._loss_input_cache=None
   caches=[encoder.end_training_inputs() for encoder in encoders] if enabled else []
  stats['training_input_cache']=caches
  return stats

 def _update(self,episodes):
  if type(self.feedforward_window) is not int or self.feedforward_window<1:raise ValueError('Invalid feedforward compute window')
  if not episodes or any(e['version']!=self.version or 'group_advantage' not in e or not e.get('combat') or (self.include_draft and not e.get('draft')) or (not self.include_draft and e.get('draft')) for e in episodes):raise ValueError('Invalid/stale GRPO batch')
  # IPC views are for cheap transport, not repeated training traversal.
  # Freeze the same raw arrays once before GPU threads/epochs revisit them.
  preparation_started=time.perf_counter()
  from .typed_entity_tensorizer import replay_payload
  raw_nodes={}
  for episode in episodes:
   for step in episode['combat']+(episode.get('draft',[]) if self.include_draft else []):
    observation=step['observation'];payload=observation.get('typed_entities')
    if payload is not None and payload.get('numeric_nodes')==4:
     step['observation']=dict(observation,typed_entities=replay_payload(payload,raw_nodes))
  preparation_seconds=time.perf_counter()-preparation_started
  before=parameter_vector(self.model);groups={n:parameter_vector(getattr(self.model,n)) for n in ['backbone','draft','combat']}
  rows=[];errors=[];kls=[];steps=0;stopped=False;norm=0.;epoch_metrics=[]
  with ThreadPoolExecutor(max_workers=len(self.devices)) as executor:
   for epoch in range(self.epochs):
    epoch_rows=[];order=list(episodes)
    if not all('device_group' in e for e in order):random.shuffle(order)
    for first in range(0,len(order),self.minibatch_episodes):
     batch=order[first:first+self.minibatch_episodes]
     if getattr(self,'optimize_updates',True):
      from torch._utils import _flatten_dense_tensors,_unflatten_dense_tensors
      with torch.no_grad():
       packed_parameters=_flatten_dense_tensors(list(self.model.parameters()))
       for replica in self.replicas[1:]:
        parameters=list(replica.parameters());flat=packed_parameters.to(replica.device)
        torch._foreach_copy_(parameters,_unflatten_dense_tensors(flat,parameters))
     else:
      for replica in self.replicas[1:]:replica.load_state_dict(self.model.state_dict())
     shards=([[e for e in batch if e['device_group']==i] for i in range(len(self.devices))] if all('device_group' in e for e in batch) else [batch[i::len(self.devices)] for i in range(len(self.devices))])
     futures=[executor.submit(self._shard,replica,shard,len(batch)) for replica,shard in zip(self.replicas,shards) if shard]
     current=[row for future in futures for row in future.result()]
     rows.extend(current)
     epoch_rows.extend(current)
     phase_kls=[sum(r[4] for r in current if r[0]==phase)/sum(r[0]==phase for r in current) for phase in ('draft','combat') if any(r[0]==phase for r in current)]
     kl=max(phase_kls);kls.append(kl)
     if epoch==0 and first==0:errors.extend(abs(r[3]) for r in current)
     if self.target_kl is not None and kl>self.target_kl:
      stopped=True;self.optimizer.zero_grad(set_to_none=True);break
     main=dict(self.model.named_parameters())
     for replica in self.replicas[1:]:
      pairs=[(main[name],p.grad) for name,p in replica.named_parameters() if p.grad is not None]
      if getattr(self,'optimize_updates',True) and pairs:
       flat=_flatten_dense_tensors([g for _,g in pairs]).to(self.model.device)
       gradients=_unflatten_dense_tensors(flat,[g for _,g in pairs])
      else:gradients=[g.to(self.model.device) for _,g in pairs]
      for (dest,_),gradient in zip(pairs,gradients):
       if dest.grad is None:dest.grad=gradient.clone()
       else:dest.grad.add_(gradient)
     norm=float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),.5))
     if not math.isfinite(norm):raise RuntimeError('Nonfinite multi-GPU GRPO gradient')
     self.optimizer.step();steps+=1
    def epoch_phase(phase):
     selected=[r for r in epoch_rows if r[0]==phase]
     return ({'approx_kl':sum(r[4] for r in selected)/len(selected),'clip_fraction':sum(r[5] for r in selected)/len(selected)} if selected else None)
    epoch_metrics.append({'epoch':epoch+1,'draft':epoch_phase('draft'),'combat':epoch_phase('combat')})
    if stopped:break
  self.version+=1;planned=self.epochs*math.ceil(len(episodes)/self.minibatch_episodes)
  def phase_stats(phase):
   selected=[r for r in rows if r[0]==phase]
   if not selected:return None
   return dict(policy_loss=sum(r[1] for r in selected)/len(selected),value_loss=0.,entropy=sum(r[2] for r in selected)/len(selected),mean_log_ratio=sum(r[3] for r in selected)/len(selected),approx_kl=sum(r[4] for r in selected)/len(selected),clip_fraction=sum(r[5] for r in selected)/len(selected),old_critic_explained_variance=None)
  stats=dict(version=self.version,advantage_method='grpo',critic_used=False,sequence_normalized=True,devices=[str(d) for d in self.devices],episodes=len(episodes),numeric_replay=bool(self.numeric_replay),feedforward_window=self.feedforward_window,vectorized_recurrent=bool(self.model.combat.recurrent),minibatch_episodes=self.minibatch_episodes,transitions=dict(draft=sum(len(e.get('draft',[])) for e in episodes),combat=sum(len(e['combat']) for e in episodes)),parameter_delta_norm=float((parameter_vector(self.model)-before).norm()),gradient_norm=norm,kl_early_stop=stopped,epochs_attempted=epoch+1,optimizer_steps=steps,planned_optimizer_steps=planned,minibatches_evaluated=len(kls),initial_replay_max_abs_log_ratio=max(errors,default=0.),maximum_minibatch_kl=max(kls,default=0.),draft=phase_stats('draft'),combat=phase_stats('combat'),parameter_deltas={n:float((parameter_vector(getattr(self.model,n))-v).norm()) for n,v in groups.items()})
  stats['input_preparation_seconds']=preparation_seconds
  stats['epoch_metrics']=epoch_metrics
  stats['learning_rate_factor']=self.adapt_learning_rates(stats['maximum_minibatch_kl'],steps,planned)
  stats['learning_rates']=[g['lr'] for g in self.optimizer.param_groups]
  return stats
