"""Matched capacity controls for the evidence-led resource-sequencing study.

All branches retain the original shared field encoder and cell decoder. The
feedforward and GRU adapters have nearly equal active parameter counts. Dynamic
versus context feedforward models have exactly the same parameter shapes.
"""
import torch
from torch import nn
from .resource_sequence import ResourceSequenceHead

class FeedForwardMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(568,384),nn.SiLU(),nn.Linear(384,128),nn.SiLU())
    def forward(self,x,hidden=None):
        y=self.net(x)
        return y,y[:,-1].unsqueeze(0)

class MatchedResourceController(ResourceSequenceHead):
    def __init__(self,variant):
        if variant not in ('ff-dynamic','ff-context','gru-context'):raise ValueError(variant)
        super().__init__('dynamic-only' if variant=='ff-dynamic' else 'plan-context')
        self.variant=variant
        if variant.startswith('ff-'):self.memory=FeedForwardMemory()
        # Isolate resource/count/WAIT selection: spatial scoring remains original.
        self.cell_query_delta.requires_grad_(False)

    def trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
