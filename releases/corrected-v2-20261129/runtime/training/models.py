"""Independent small draft and recurrent combat actor critics."""
import torch
from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, feature_size, action_count, *, recurrent=False, hidden_size=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(feature_size, hidden_size), nn.Tanh(),
                                     nn.Linear(hidden_size, hidden_size), nn.Tanh())
        self.memory = nn.GRU(hidden_size, hidden_size, batch_first=True) if recurrent else None
        self.policy = nn.Linear(hidden_size, action_count)
        self.value = nn.Linear(hidden_size, 1)
        nn.init.orthogonal_(self.policy.weight, gain=.01)
        nn.init.zeros_(self.policy.bias)
        self.action_count = action_count

    def forward(self, inputs, hidden=None):
        # Inputs [batch,time,features]; the full training sequence starts at
        # the true episode boundary, so recurrent state is recomputed exactly.
        encoded = self.encoder(inputs)
        if self.memory is not None:
            encoded, hidden = self.memory(encoded, hidden)
        return self.policy(encoded), self.value(encoded).squeeze(-1), hidden

    @torch.no_grad()
    def act(self, features, mask, hidden=None, *, greedy=False):
        device = next(self.parameters()).device
        x = torch.tensor(features, dtype=torch.float32, device=device).view(1, 1, -1)
        logits, values, hidden = self(x, hidden)
        valid = torch.tensor(mask, dtype=torch.bool, device=device)
        if not valid.any():
            raise ValueError('No permitted action')
        distribution = Categorical(logits=logits[0, 0].masked_fill(~valid, -1e9))
        action = distribution.logits.argmax() if greedy else distribution.sample()
        return int(action), float(distribution.log_prob(action)), float(values[0, 0]), hidden


def parameter_vector(model):
    return torch.cat([p.detach().reshape(-1).cpu() for p in model.parameters()]).clone()
