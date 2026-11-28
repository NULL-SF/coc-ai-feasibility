"""Entity-set transformer and joint action/position scoring primitives.

This module is independent of the existing spatial policy: callers supply typed
entity and operation embeddings, and the original engine's legality masks.
"""
import torch
from torch import nn
from torch.distributions import Categorical


class EntitySetNetwork(nn.Module):
    def __init__(self, width=64, heads=4, layers=2, query_chunk=2048):
        super().__init__()
        if width % heads or query_chunk < 1:
            raise ValueError('Invalid attention width or chunk size')
        self.width, self.query_chunk = width, query_chunk
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=0.,
                                           batch_first=True, norm_first=True)
        self.entities = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.scene = nn.Parameter(torch.zeros(1, 1, width))
        self.operation_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.position_features = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        self.position_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.operation_score = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 1))
        self.position_score = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.position_query = nn.Linear(width * 2, width)
        self.position_bias = nn.Linear(width, 1)

    def forward(self, entities, entity_mask, operations, operation_mask, coordinates,
                position_mask, spatial, *, return_features=False, operation_bias=None):
        """Return scores for each operation and its legal locations.

        Shapes: entities [B,E,D], entity_mask [B,E], operations [B,A,D],
        operation_mask [B,A], coordinates [P,2], position_mask [B,A,P],
        spatial [B,A]. Masks use True for valid entries. Coordinates must be
        normalized consistently with input coordinates. Nonspatial actions
        use the extra final position slot; spatial actions cannot use that slot.
        """
        batch, count, width = entities.shape
        if width != self.width or operations.shape[0] != batch:
            raise ValueError('Invalid token dimensions')
        if entity_mask.shape != (batch, count) or operation_mask.shape != operations.shape[:2]:
            raise ValueError('Invalid token masks')
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError('Invalid candidate coordinates')
        if position_mask.shape != (*operation_mask.shape, len(coordinates)) or spatial.shape != operation_mask.shape:
            raise ValueError('Invalid action masks')
        scene = self.scene.expand(batch, -1, -1)
        tokens = torch.cat((scene, entities), dim=1)
        valid = torch.cat((torch.ones(batch, 1, dtype=torch.bool, device=entities.device), entity_mask.bool()), dim=1)
        encoded = self.entities(tokens, src_key_padding_mask=~valid)
        summary = encoded[:, 0]
        op_context, _ = self.operation_attention(operations, encoded, encoded, key_padding_mask=~valid, need_weights=False)
        op = operations + op_context
        op_logits = self.operation_score(torch.cat((op, summary[:, None].expand_as(op)), -1)).squeeze(-1)
        if operation_bias is not None:
            if operation_bias.shape != op_logits.shape:raise ValueError('Invalid operation bias')
            op_logits = op_logits + operation_bias
        result = []
        query = self.position_query(torch.cat((op, summary[:, None].expand_as(op)), -1)) if len(coordinates) else None
        for start in range(0, len(coordinates), self.query_chunk):
            q = self.position_features(coordinates[start:start+self.query_chunk])[None].expand(batch, -1, -1)
            ctx, _ = self.position_attention(q, encoded, encoded, key_padding_mask=~valid, need_weights=False)
            pos = q + ctx
            key = self.position_score(pos)
            compatibility = torch.einsum('bad,bpd->bap', query, key) / self.width**.5
            result.append(compatibility + self.position_bias(pos).transpose(1, 2) + op_logits[:, :, None])
        spatial_logits = torch.cat(result, -1) if result else op_logits.new_empty((*op_logits.shape, 0))
        legal = operation_mask.bool()[:, :, None] & spatial.bool()[:, :, None] & position_mask.bool()
        # Position is a conditional choice within each operation: subtracting
        # log(candidate count) avoids favoring operations merely because they
        # have more legal cells. Relative position scores remain learnable.
        count = legal.sum(dim=-1, keepdim=True).clamp_min(1)
        spatial_logits = (spatial_logits - count.to(spatial_logits.dtype).log()).masked_fill(~legal, -torch.inf)
        nonspatial = op_logits.masked_fill(~(operation_mask.bool() & ~spatial.bool()), -torch.inf)
        logits = torch.cat((spatial_logits, nonspatial[:, :, None]), -1)
        if not torch.isfinite(logits.flatten(1)).any(dim=1).all():
            raise ValueError('No legal action')
        return (logits, op, summary) if return_features else logits

    @staticmethod
    def distribution(logits):
        return Categorical(logits=logits.flatten(1))
