"""PPO over conditional resource/location/count actions with recurrent replay."""
import math
import torch
from .learner import advantages
from .models import parameter_vector

class SpatialPPOLearner:
    def __init__(self,model,*,learning_rate=.0003,epochs=2,clip=.2,entropy=.002,gae_lambda=.995):
        self.model=model;self.optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)
        self.epochs=epochs;self.clip=clip;self.entropy=entropy;self.gae_lambda=gae_lambda;self.version=0

    def update(self,trajectories):
        if not trajectories or any(t['policy_version']!=self.version for t in trajectories):raise ValueError('Empty/stale batch')
        before=parameter_vector(self.model);prepared=[];all_adv=[]
        for t in trajectories:
            adv,ret=advantages(t['steps'],gae_lambda=self.gae_lambda)
            prepared.append((t['steps'],adv,ret));all_adv.extend(adv)
        device=self.model.device
        a=torch.tensor(all_adv,device=device);mean=a.mean();std=a.std(unbiased=False).clamp_min(1e-6)
        for epoch in range(self.epochs):
            self.optimizer.zero_grad(set_to_none=True);stats=[]
            for steps,adv,ret in prepared:
                hidden=None;terms=[]
                for i,s in enumerate(steps):
                    logp,value,ent,hidden=self.model.evaluate(s['observation'],s['action'],hidden)
                    ratio=(logp-s['log_prob']).exp();normalized=(adv[i]-mean)/std
                    policy=-torch.minimum(ratio*normalized,ratio.clamp(1-self.clip,1+self.clip)*normalized)
                    vl=(value-ret[i]).square();loss=policy+.5*vl-self.entropy*ent
                    if not torch.isfinite(loss):raise RuntimeError('Non-finite spatial loss')
                    terms.append(loss/len(all_adv))
                    stats.append([float(loss.detach()),float(policy.detach()),float(vl.detach()),float(ent.detach())])
                    # Truncated BPTT at 16 decisions; hidden values still carry the
                    # whole observation history. Reward-to-go includes true ending.
                    if (i+1)%16==0 or i+1==len(steps):
                        torch.stack(terms).sum().backward();terms=[];hidden=hidden.detach()
            norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),.5)
            if not math.isfinite(float(norm)):raise RuntimeError('Non-finite spatial gradient')
            self.optimizer.step()
        self.version+=1
        return dict(version=self.version,transitions=len(all_adv),loss=sum(s[0] for s in stats)/len(stats),
                    policy_loss=sum(s[1] for s in stats)/len(stats),value_loss=sum(s[2] for s in stats)/len(stats),
                    entropy=sum(s[3] for s in stats)/len(stats),gradient_norm=float(norm),
                    parameter_delta_norm=float((parameter_vector(self.model)-before).norm()))
