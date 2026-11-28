"""Full-episode recurrent PPO with elapsed-time GAE and independent optimizers."""
import math
import torch
from torch.distributions import Categorical
from .models import parameter_vector


def advantages(steps, *, gae_lambda=.995, nominal_ticks=8, bootstrap=0.):
    if not steps:
        raise ValueError('Empty trajectory')
    result = [0.]*len(steps)
    trace = 0.
    following_value = float(bootstrap)
    for index in range(len(steps)-1, -1, -1):
        step = steps[index]
        continuation = 0. if step['terminated'] else 1.
        delta = step['reward']+continuation*following_value-step['value']
        trace = delta+continuation*(gae_lambda**(step['ticks']/nominal_ticks))*trace
        result[index] = trace
        following_value = step['value']
    # gamma=1 finite-horizon objective. Value targets use actual reward-to-go,
    # not a chunk tail incorrectly labelled terminal.
    returns = [0.]*len(steps)
    total = float(bootstrap)
    for index in range(len(steps)-1, -1, -1):
        if steps[index]['terminated']:
            total = 0.
        total = steps[index]['reward']+total
        returns[index] = total
    return result, returns


class PPOLearner:
    def __init__(self, model, *, learning_rate=.003, epochs=4, clip=.2, entropy=.01, gae_lambda=.995):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.epochs, self.clip, self.entropy, self.gae_lambda = epochs, clip, entropy, gae_lambda
        self.version = 0

    def update(self, trajectories):
        if not trajectories or any(t['policy_version'] != self.version for t in trajectories):
            raise ValueError('Empty or stale-policy PPO batch')
        device = next(self.model.parameters()).device
        before = parameter_vector(self.model)
        prepared = []
        all_adv = []
        for trajectory in trajectories:
            adv, targets = advantages(trajectory['steps'], gae_lambda=self.gae_lambda,
                                      bootstrap=trajectory.get('bootstrap', 0.))
            prepared.append((trajectory['steps'], adv, targets))
            all_adv.extend(adv)
        normalization = torch.tensor(all_adv, dtype=torch.float32, device=device)
        mean, std = normalization.mean(), normalization.std(unbiased=False).clamp_min(1e-6)
        last = {}
        for _ in range(self.epochs):
            logps, oldlogps, values, targets, advantages_flat, entropies = [], [], [], [], [], []
            for steps, adv, ret in prepared:
                inputs = torch.tensor([s['features'] for s in steps], dtype=torch.float32, device=device).unsqueeze(0)
                logits, predictions, _ = self.model(inputs)
                mask = torch.tensor([s['mask'] for s in steps], dtype=torch.bool, device=device)
                distribution = Categorical(logits=logits[0].masked_fill(~mask, -1e9))
                actions = torch.tensor([s['action'] for s in steps], dtype=torch.long, device=device)
                logps.append(distribution.log_prob(actions))
                oldlogps.append(torch.tensor([s['log_prob'] for s in steps], device=device))
                values.append(predictions[0])
                targets.append(torch.tensor(ret, device=device))
                advantages_flat.append((torch.tensor(adv, device=device)-mean)/std)
                entropies.append(distribution.entropy())
            logp, oldlogp = torch.cat(logps), torch.cat(oldlogps)
            advantage = torch.cat(advantages_flat)
            ratio = (logp-oldlogp).exp()
            policy_loss = -torch.minimum(ratio*advantage, ratio.clamp(1-self.clip, 1+self.clip)*advantage).mean()
            value_loss = (torch.cat(values)-torch.cat(targets)).square().mean()
            entropy = torch.cat(entropies).mean()
            loss = policy_loss+.5*value_loss-self.entropy*entropy
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite PPO loss')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), .5)
            if not math.isfinite(float(norm)):
                raise RuntimeError('Non-finite PPO gradients')
            self.optimizer.step()
            last = {'loss': float(loss.detach()), 'policy_loss': float(policy_loss.detach()),
                    'value_loss': float(value_loss.detach()), 'entropy': float(entropy.detach()),
                    'gradient_norm': float(norm), 'approx_kl': float((oldlogp-logp).mean().detach()),
                    'clip_fraction': float(((ratio-1).abs()>self.clip).float().mean().detach())}
        self.version += 1
        last.update(version=self.version, transitions=len(all_adv),
                    parameter_delta_norm=float((parameter_vector(self.model)-before).norm()),
                    advantage_std=float(normalization.std(unbiased=False)))
        return last
