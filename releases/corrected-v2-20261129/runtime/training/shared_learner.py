"""Joint on-policy PPO: one shared encoder optimizer, balanced phase losses."""
import math
import random
import torch
from .learner import advantages
from .models import parameter_vector
from .recurrent_replay import recurrent_windows
from .observation_transport import entity_arrays


class SharedPPOLearner:
    def __init__(self,model,*,learning_rate=.0003,backbone_learning_rate=.0001,epochs=3,
                 minibatch_episodes=8,clip=.2,entropy=.003,value_weight=.2,
                 advantage_method='gae',gae_lambda=.995,target_kl=None,adaptive_kl=False,
                 draft_advantage_method=None,critic_target='mc'):
        self.draft_advantage_method=draft_advantage_method
        self.critic_target=critic_target
        if critic_target not in ('mc','lambda_return'):raise ValueError('Unknown critic target')
        self.vectorized_recurrent=False
        self.numeric_replay=False
        self.feedforward_window=64
        self.model=model;self.version=0;
        if advantage_method=='grpo':
            value_weight=0.
            for head in (model.draft.value,model.combat.value):
                for parameter in head.parameters():parameter.requires_grad_(False)
        self.epochs=epochs;self.minibatch_episodes=minibatch_episodes
        self.clip=clip;self.entropy=entropy;self.value_weight=value_weight
        if advantage_method not in ('gae','mc','grpo'):raise ValueError('Unknown advantage estimator')
        self.advantage_method=advantage_method;self.gae_lambda=gae_lambda;self.target_kl=target_kl;self.adaptive_kl=adaptive_kl
        if adaptive_kl and (target_kl is None or target_kl<=0):raise ValueError("Adaptive KL requires a positive target")
        self.optimizer=torch.optim.Adam([
            dict(params=list(model.backbone.parameters()),lr=backbone_learning_rate),
            dict(params=list(model.draft.parameters())+list(model.combat.parameters()),lr=learning_rate)])
        if getattr(model.backbone,'configuration_item_encoder',None) is not None:
            from .model_initialization import migrate_configuration_optimizer
            self.optimizer.register_load_state_dict_pre_hook(migrate_configuration_optimizer)
        self.maximum_learning_rates=[g['lr'] for g in self.optimizer.param_groups]
        ids=[id(p) for g in self.optimizer.param_groups for p in g['params']]
        if len(ids)!=len(set(ids)):raise ValueError('Shared parameters registered twice in optimizer')

    def adapt_learning_rates(self,maximum_kl,optimizer_steps,planned_steps):
        if not self.adaptive_kl:return 1.
        factor=1.
        if maximum_kl>1.5*self.target_kl:
            factor=max(.5,math.sqrt(self.target_kl/maximum_kl))
        elif optimizer_steps==planned_steps and maximum_kl<.5*self.target_kl:
            factor=1.1
        for group,maximum in zip(self.optimizer.param_groups,self.maximum_learning_rates):
            group['lr']=min(maximum,max(maximum*.01,group['lr']*factor))
        return factor

    def calibrate_combat_value(self,episodes):
        """Fit only the combat value head; keep both policies and encoder fixed."""
        flags={p:p.requires_grad for p in self.model.parameters()}
        optimizer=torch.optim.Adam(self.model.combat.value.parameters(),lr=self.maximum_learning_rates[-1])
        errors=[]
        try:
            for p in self.model.parameters():p.requires_grad_(False);p.grad=None
            for p in self.model.combat.value.parameters():p.requires_grad_(True)
            for first in range(0,len(episodes),self.minibatch_episodes):
                trajectories=[]
                for episode in episodes[first:first+self.minibatch_episodes]:
                    steps=episode['combat'];_,returns=advantages(steps,gae_lambda=1.)
                    trajectories.append((steps,[0.]*len(steps),returns))
                size=sum(len(t[0]) for t in trajectories);optimizer.zero_grad(set_to_none=True)
                for window,_,values,_ in recurrent_windows(self.model.combat,trajectories):
                    target=values.new_tensor([r[2] for r in window]);loss=(values-target).square()
                    (loss.sum()/size).backward();errors.extend(loss.detach().cpu().tolist())
                optimizer.step()
        finally:
            for p,flag in flags.items():p.requires_grad_(flag);p.grad=None
        self.version+=1
        return dict(value_loss=sum(errors)/len(errors),samples=len(errors),actor_updated=False)

    def update(self,episodes):
        if not episodes or any(e['version']!=self.version for e in episodes):raise ValueError('Empty/stale shared batch')
        if type(self.feedforward_window) is not int or self.feedforward_window<1:raise ValueError('Invalid feedforward compute window')
        prepared=[];raw={'draft':[],'combat':[]};entity_cache={}
        for episode in episodes:
            entry={}
            for phase in ('draft','combat'):
                steps=episode.get(phase,[])
                if not steps:continue
                if self.numeric_replay:
                    packed_steps=[]
                    for step in steps:
                        observation=step['observation']
                        if 'entity_arrays' not in observation:
                            rows=observation['entities'];key=id(rows)
                            if key not in entity_cache:entity_cache[key]=entity_arrays(rows)
                            observation=dict(observation);observation.pop('entities');observation['entity_arrays']=entity_cache[key]
                        packed_steps.append(dict(step,observation=observation))
                    steps=packed_steps
                method=self.draft_advantage_method if phase=='draft' and self.draft_advantage_method else self.advantage_method
                if method=='grpo':
                    if 'group_advantage' not in episode:raise ValueError('Missing GRPO group advantage')
                    adv=[float(episode['group_advantage'])]*len(steps)
                    ret=[0.]*len(steps)
                    steps=[dict(step,grpo_weight=1/len(steps)) for step in steps]
                else:adv,ret=advantages(steps,gae_lambda=1. if method=='mc' else self.gae_lambda)
                if phase=='combat' and self.critic_target=='lambda_return':
                    ret=[a+s['value'] for a,s in zip(adv,steps)]
                entry[phase]=(steps,adv,ret);raw[phase].extend(adv)
            prepared.append(entry)
        device=self.model.device
        normal={}
        for phase,values in raw.items():
            if values:
                t=torch.tensor(values,device=device);normal[phase]=(t.new_tensor(0.),t.new_tensor(1.)) if self.advantage_method=='grpo' else (t.mean(),t.std(unbiased=False).clamp_min(1e-6))
        before=parameter_vector(self.model);stats=[]
        group_before={p:parameter_vector(getattr(self.model,p)) for p in ('backbone','draft','combat')}
        stopped=False;optimizer_steps=0;minibatches_evaluated=0;initial_replay_errors=[];minibatch_kls=[]
        for epoch in range(self.epochs):
            order=list(range(len(prepared)));random.shuffle(order)
            for first in range(0,len(order),self.minibatch_episodes):
                minibatches_evaluated+=1
                batch=[prepared[i] for i in order[first:first+self.minibatch_episodes]]
                phase_sizes={p:sum(len(e[p][0]) for e in batch if p in e) for p in ('draft','combat')}
                active=sum(n>0 for n in phase_sizes.values())
                phase_episodes={p:sum(p in e for e in batch) for p in phase_sizes}
                self.optimizer.zero_grad(set_to_none=True)
                batch_kl={p:[] for p in normal}
                if not self.model.combat.recurrent:
                    for phase,size in phase_sizes.items():
                        if not size:continue
                        rows=[(step,adv[i],returns[i]) for entry in batch if phase in entry
                            for steps,adv,returns in [entry[phase]] for i,step in enumerate(steps)]
                        mean,std=normal[phase];model=getattr(self.model,phase)
                        for offset in range(0,len(rows),self.feedforward_window):
                            window=rows[offset:offset+self.feedforward_window]
                            lp,value,ent=model.evaluate_batch([r[0]['observation'] for r in window],[r[0]['action'] for r in window])
                            old=lp.new_tensor([r[0]['log_prob'] for r in window])
                            adv=lp.new_tensor([r[1] for r in window]);returns=lp.new_tensor([r[2] for r in window])
                            log_ratio=lp-old;ratio=log_ratio.exp();adv=(adv-mean)/std
                            pl=-torch.minimum(ratio*adv,ratio.clamp(1-self.clip,1+self.clip)*adv)
                            vl=(value-returns).square()
                            terms=pl+self.value_weight*vl-self.entropy*ent
                            if self.advantage_method=='grpo':terms=terms*lp.new_tensor([r[0]['grpo_weight'] for r in window])
                            loss=terms.sum()/(active*(phase_episodes[phase] if self.advantage_method=='grpo' else size))
                            if not torch.isfinite(loss):raise RuntimeError('Non-finite shared PPO loss')
                            loss.backward()
                            metrics=torch.stack((pl.detach(),vl.detach(),ent.detach(),log_ratio.detach(),(ratio-1-log_ratio).detach(),((ratio-1).abs()>self.clip).float().detach()),1)
                            for row in metrics.cpu().tolist():
                                stats.append((phase,*row));batch_kl[phase].append(row[4])
                                if epoch==0 and first==0:initial_replay_errors.append(abs(row[3]))
                elif self.vectorized_recurrent:
                    for phase,size in phase_sizes.items():
                        if not size:continue
                        mean,std=normal[phase];model=getattr(self.model,phase)
                        trajectories=[entry[phase] for entry in batch if phase in entry]
                        for window,lp,value,ent in recurrent_windows(model,trajectories):
                            old=lp.new_tensor([r[0]['log_prob'] for r in window]);adv=lp.new_tensor([r[1] for r in window]);returns=lp.new_tensor([r[2] for r in window])
                            log_ratio=lp-old;ratio=log_ratio.exp();adv=(adv-mean)/std
                            pl=-torch.minimum(ratio*adv,ratio.clamp(1-self.clip,1+self.clip)*adv);vl=(value-returns).square()
                            terms=pl+self.value_weight*vl-self.entropy*ent
                            if self.advantage_method=='grpo':terms=terms*lp.new_tensor([r[0]['grpo_weight'] for r in window])
                            loss=terms.sum()/(active*(phase_episodes[phase] if self.advantage_method=='grpo' else size))
                            if not torch.isfinite(loss):raise RuntimeError('Non-finite recurrent PPO loss')
                            loss.backward()
                            metrics=torch.stack((pl.detach(),vl.detach(),ent.detach(),log_ratio.detach(),(ratio-1-log_ratio).detach(),((ratio-1).abs()>self.clip).float().detach()),1)
                            for row in metrics.cpu().tolist():
                                stats.append((phase,*row));batch_kl[phase].append(row[4])
                                if epoch==0 and first==0:initial_replay_errors.append(abs(row[3]))
                else:
                    for entry in batch:
                        for phase,(steps,adv,returns) in entry.items():
                            hidden=None;terms=[];model=getattr(self.model,phase);mean,std=normal[phase]
                            # Encode complete TBPTT windows together. GroupNorm is
                            # per sample; recurrence and phase weighting stay unchanged.
                            for offset in range(0,len(steps),16):
                                window=steps[offset:offset+16]
                                fused,maps=self.model.backbone.forward_batch([s['observation'] for s in window])
                                metrics=[]
                                for j,s in enumerate(window):
                                    i=offset+j
                                    lp,value,ent,hidden=model.evaluate(s['observation'],s['action'],hidden,
                                        encoded=(fused[j:j+1],maps[j:j+1]))
                                    ratio=(lp-s['log_prob']).exp();a=(adv[i]-mean)/std
                                    log_ratio=lp-s['log_prob']
                                    pl=-torch.minimum(ratio*a,ratio.clamp(1-self.clip,1+self.clip)*a)
                                    vl=(value-returns[i]).square()
                                    loss=pl+self.value_weight*vl-self.entropy*ent
                                    terms.append(loss*s.get('grpo_weight',1)/(active*(phase_episodes[phase] if self.advantage_method=='grpo' else phase_sizes[phase])))
                                    metrics.append(torch.stack((pl.detach(),vl.detach(),ent.detach(),log_ratio.detach(),
                                        (ratio-1-log_ratio).detach(),((ratio-1).abs()>self.clip).float().detach())))
                                total=torch.stack(terms).sum()
                                if not torch.isfinite(total):raise RuntimeError('Non-finite shared PPO loss')
                                total.backward();terms=[];hidden=hidden.detach()
                                # One host transfer per window instead of five per step.
                                for row in torch.stack(metrics).cpu().tolist():
                                    stats.append((phase,*row));batch_kl[phase].append(row[4])
                                    if epoch==0 and first==0:initial_replay_errors.append(abs(row[3]))
                minibatch_kls.extend(sum(v)/len(v) for v in batch_kl.values() if v)
                if self.target_kl is not None and any(sum(v)/len(v)>self.target_kl for v in batch_kl.values() if v):
                    self.optimizer.zero_grad(set_to_none=True);stopped=True;break
                norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),.5)
                if not math.isfinite(float(norm)):raise RuntimeError('Non-finite gradient')
                self.optimizer.step();optimizer_steps+=1
            if stopped:break
        self.version+=1
        result=dict(version=self.version,numeric_replay=self.numeric_replay,feedforward_window=self.feedforward_window,episodes=len(episodes),minibatch_episodes=self.minibatch_episodes,
                    transitions={p:len(v) for p,v in raw.items()},parameter_delta_norm=float((parameter_vector(self.model)-before).norm()),gradient_norm=float(norm) if 'norm' in locals() else 0.,
                    kl_early_stop=stopped,epochs_attempted=epoch+1,advantage_method=self.advantage_method,
                    vectorized_recurrent=self.vectorized_recurrent and self.model.combat.recurrent,optimizer_steps=optimizer_steps,planned_optimizer_steps=self.epochs*math.ceil(len(prepared)/self.minibatch_episodes),
                    minibatches_evaluated=minibatches_evaluated,initial_replay_max_abs_log_ratio=max(initial_replay_errors,default=0.),
                    maximum_minibatch_kl=max(minibatch_kls,default=0.))
        for phase in normal:
            rows=[r for r in stats if r[0]==phase]
            result[phase]=dict(policy_loss=sum(r[1] for r in rows)/len(rows),value_loss=sum(r[2] for r in rows)/len(rows),
                               entropy=sum(r[3] for r in rows)/len(rows),mean_log_ratio=sum(r[4] for r in rows)/len(rows),
                               approx_kl=sum(r[5] for r in rows)/len(rows),clip_fraction=sum(r[6] for r in rows)/len(rows))
            predictions=[step['value'] for entry in prepared if phase in entry for step in entry[phase][0]]
            targets=[v for entry in prepared if phase in entry for v in entry[phase][2]]
            target_mean=sum(targets)/len(targets);errors=[v-p for v,p in zip(targets,predictions)];error_mean=sum(errors)/len(errors)
            target_var=sum((v-target_mean)**2 for v in targets)/len(targets)
            error_var=sum((v-error_mean)**2 for v in errors)/len(errors)
            result[phase]['old_critic_explained_variance']=1-error_var/target_var if target_var>1e-12 else None
        if self.advantage_method=='grpo':
            for phase in normal:
                result[phase]['value_loss']=0.
                result[phase]['old_critic_explained_variance']=None
            result['critic_used']=False
            result['sequence_normalized']=True
        result['learning_rate_factor']=self.adapt_learning_rates(result['maximum_minibatch_kl'],optimizer_steps,result['planned_optimizer_steps'])
        result['learning_rates']=[g['lr'] for g in self.optimizer.param_groups]
        result['parameter_deltas']={p:float((parameter_vector(getattr(self.model,p))-v).norm()) for p,v in group_before.items()}
        return result
