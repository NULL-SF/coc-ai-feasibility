"""Shared quantity keys without expanding a key vector for every candidate.

The layout contains only immutable action-support metadata. Learned features
are recomputed on every forward, and equal (maximum, wait) types share their
keys inside that graph. Projected queries remain independent candidate rows.
"""
import math

import numpy as np
import torch
from torch.nn import functional as F


def build_quantity_layout(maximum, waits):
    """Pack legal key ranges and equal-support row groups on the CPU."""
    maximum = np.asarray(maximum, dtype=np.int64)
    waits = np.asarray(waits, dtype=bool)
    if maximum.ndim != 1 or waits.shape != maximum.shape:
        raise ValueError('Quantity maxima and waits must be matching vectors')
    if np.any(maximum < 1):
        raise ValueError('Quantity supports must be positive')
    types = {}
    for row, identity in enumerate(zip(maximum.tolist(), waits.tolist())):
        types.setdefault(identity, []).append(row)
    groups = []
    values = []; maxima = []; units = []; rows = []
    key_start = row_start = 0
    for (count, wait), selected in types.items():
        values.append(np.arange(1, count + 1, dtype=np.int64))
        maxima.append(np.full(count, count, dtype=np.int64))
        units.append(np.full(count, wait, dtype=bool))
        rows.extend(selected)
        groups.append((key_start, count, row_start, len(selected)))
        key_start += count
        row_start += len(selected)
    rows = np.asarray(rows, dtype=np.int64)
    return dict(values=np.concatenate(values) if values else np.empty(0, np.int64),
                maximum=np.concatenate(maxima) if maxima else np.empty(0, np.int64),
                waits=np.concatenate(units) if units else np.empty(0, bool),
                rows=rows, restore=np.argsort(rows), groups=tuple(groups),
                max_count=int(maximum.max()) if len(maximum) else 0,
                row_count=len(maximum))


def parallel_quantity_logits(head, queries, layout, tensor=None):
    """Compute the unchanged quantity scores with one key table per type.

    ``queries`` is the already projected [Q,D] tensor, so the actor can call
    the query network once for all candidate rows. An optional
    ``tensor(name, dtype)`` callback may cache the layout's constant arrays.
    Only the final [Q,max_count] scalar logits are padded; hidden keys never
    acquire a candidate-row dimension. Masked values have exactly zero mass.
    """
    if queries.ndim != 2 or queries.shape[0] != layout['row_count']:
        raise ValueError('Quantity queries do not match their support layout')
    if not layout['row_count']:
        return queries.float().new_empty((0, 0))
    if tensor is None:
        def tensor(name, dtype=torch.long):
            return torch.as_tensor(layout[name], device=queries.device, dtype=dtype)
    keys = head.embeddings(tensor('values', torch.long), tensor('maximum', torch.long),
                           tensor('waits', torch.bool))
    bias = head.bias(keys).float().squeeze(-1)
    ordered_queries = queries.index_select(0, tensor('rows', torch.long))
    results = []
    # Casting alone is insufficient inside BF16 autocast: matmul must remain
    # FP32, like the former explicit multiply-and-sum score reduction.
    with torch.autocast(queries.device.type, enabled=False):
        for key_start, count, row_start, row_count in layout['groups']:
            selected_keys = keys.narrow(0, key_start, count).float()
            selected_queries = ordered_queries.narrow(0, row_start, row_count).float()
            logits = selected_queries @ selected_keys.T / math.sqrt(queries.shape[-1])
            logits = logits + bias.narrow(0, key_start, count)
            results.append(F.pad(logits, (0, layout['max_count'] - count), value=-torch.inf))
    return torch.cat(results).index_select(0, tensor('restore', torch.long))
