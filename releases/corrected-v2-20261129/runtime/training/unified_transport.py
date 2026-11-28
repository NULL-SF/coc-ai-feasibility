"""Lossless shared numeric nodes, including conditional choice candidates."""
import numpy as np
from .typed_entity_tensorizer import freeze_draft_payload,replay_payload,FlatGraph,FlatRoots,AttributeSlice


def prepare(observation,cache=None,*,wire=False):
    if observation.get('_unified_numeric'):return observation
    cache={} if cache is None else cache
    payload=observation['typed_entities'];raw=dict(payload)
    tokens=[t for action in observation['legal_actions'] for t in action['choices']]
    raw['operations']=[t['node'] for t in tokens]
    numeric=freeze_draft_payload(raw,cache)
    if wire:numeric=flat_shared_payload(numeric)
    cursor=0;legal=[]
    for old in observation['legal_actions']:
        choices=[]
        for t in old['choices']:
            choices.append(dict(t,node=numeric['operations'][cursor]));cursor+=1
        legal.append(dict(old,choices=choices))
    result=dict(observation,typed_entities=numeric,legal_actions=legal,_unified_numeric=True)
    return result


def restore(observation,cache):
    """Intern equal content across snapshots while preserving root multiplicity."""
    payload=dict(observation['typed_entities'])
    payload=replay_payload(payload,cache)
    cursor=0;legal=[]
    for old in observation['legal_actions']:
        choices=[]
        for t in old['choices']:
            choices.append(dict(t,node=payload['operations'][cursor]));cursor+=1
        legal.append(dict(old,choices=choices))
    return dict(observation,typed_entities=payload,legal_actions=legal)


def flat_shared_payload(payload):
    """Pack shared frozen definitions into contiguous arrays for cheap IPC."""
    ordered=[];known={}
    def visit(n):
        if id(n) not in known:
            for child in n.children:visit(child)
            known[id(n)]=len(ordered);ordered.append(n)
        return known[id(n)]
    try:
        roots={k:np.asarray([visit(n) for n in payload[k]],dtype=np.int64) for k in ('entities','resources','operations')}
        context=visit(payload['context'])
    finally:
        visit=None
    chunks=[n.arrays.unpack() if isinstance(n.arrays,AttributeSlice) else n.arrays for n in ordered]
    table=(np.concatenate([c[0] for c in chunks]),np.concatenate([c[1] for c in chunks]),np.stack([c[2] for c in chunks]),
           np.concatenate([c[3] for c in chunks]),np.concatenate([c[4] for c in chunks]),np.concatenate([c[5] for c in chunks]),
           np.cumsum([0]+[len(c[0]) for c in chunks]),np.cumsum([0]+[len(c[3]) for c in chunks]))
    graph=FlatGraph(np.asarray([(n.type_index,n.kind,n.role,i) for i,n in enumerate(ordered)],dtype=np.int64),
                    tuple(n.blob for n in ordered),tuple(n.digest for n in ordered),
                    np.asarray([known[id(c)] for n in ordered for c in n.children],dtype=np.int64),
                    np.cumsum([0]+[len(n.children) for n in ordered]),table)
    result=dict(payload,numeric_nodes=4,context=graph.node(context))
    for k,ix in roots.items():result[k]=FlatRoots(graph,ix)
    return result
