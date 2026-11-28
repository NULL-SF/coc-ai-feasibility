"""Strict baseline weight transfer for additive architecture comparisons."""
import torch
from copy import deepcopy


def migrate_configuration_optimizer(optimizer, state):
    """Retain Adam moments when the two configuration adapters are appended.

    The learner registers this hook only for models with the reviewed layout:
    old backbone parameters, two adapters, then the unchanged head group.
    """
    old=state['param_groups'];current=optimizer.param_groups
    if len(old)!=2 or len(current)!=2:return state
    if len(old[0]['params'])+2!=len(current[0]['params']) or len(old[1]['params'])!=len(current[1]['params']):return state
    # Match every saved moment to the same old parameter before adding slots.
    for saved,live in zip(old,(current[0],current[1])):
        for ident,param in zip(saved['params'],live['params']):
            for name in ('exp_avg','exp_avg_sq'):
                moment=state['state'].get(ident,{}).get(name)
                if moment is not None and moment.shape!=param.shape:
                    raise ValueError('Legacy optimizer parameter shape mismatch')
    state=deepcopy(state)
    first=max((i for g in old for i in g['params']),default=-1)+1
    state['param_groups'][0]['params'] += [first,first+1]
    return state

def initialize_baseline_residual(model,weights):
    architecture=model.backbone.architecture
    if architecture not in ('baseline','grid-attention'):
        raise ValueError('Residual initialization only supports baseline/grid-attention')
    mapped={}
    for key,value in weights.items():
        if architecture=='grid-attention' and key.startswith('backbone.map_encoder.'):
            key=key.replace('backbone.map_encoder.','backbone.map_encoder.0.',1)
        mapped[key]=value
    for phase in ('draft','combat'):
        if getattr(getattr(model,phase),'decision_adapter',None) is not None:
            for old in list(mapped):
                for head in ('resource_head','count_head'):
                    prefix=f'{phase}.{head}.'
                    if old.startswith(prefix):mapped[prefix+'base.'+old[len(prefix):]]=mapped.pop(old)
    target=model.state_dict()
    unexpected=set(mapped)-set(target)
    missing=set(target)-set(mapped)
    allowed=('backbone.map_encoder.1.',) if architecture=='grid-attention' else ()
    if model.backbone.public_stats_encoder is not None:allowed+=('backbone.public_stats_encoder.',)
    allowed+=('backbone.configuration_item_encoder.','backbone.configuration_global_encoder.')
    allowed+=tuple(f'{phase}.decision_adapter.' for phase in ('draft','combat') if getattr(getattr(model,phase),'decision_adapter',None) is not None)
    allowed+=tuple(f'{phase}.resource_map_attention.' for phase in ('draft','combat') if getattr(model,phase).resource_map_attention is not None)
    if unexpected or any(not key.startswith(allowed) for key in missing):
        raise ValueError(f'Incompatible baseline transfer: unexpected={unexpected}, missing={missing}')
    # Check shapes before mutation. Every source parameter must be retained.
    if any(target[key].shape!=value.shape for key,value in mapped.items()):
        raise ValueError('Baseline transfer shape mismatch')
    model.load_state_dict(mapped,strict=False)
    with torch.no_grad():
        if architecture=='grid-attention':
            model.backbone.map_encoder[1].fuse.weight.zero_();model.backbone.map_encoder[1].fuse.bias.zero_()
        if model.backbone.public_stats_encoder is not None:
            model.backbone.public_stats_encoder[-1].weight.zero_();model.backbone.public_stats_encoder[-1].bias.zero_()
        for phase in (model.draft,model.combat):
            if getattr(phase,'decision_adapter',None) is not None:phase.decision_adapter.zero_outputs()
            if phase.resource_map_attention is not None:
                phase.resource_map_attention.out_proj.weight.zero_();phase.resource_map_attention.out_proj.bias.zero_()
    return dict(mode='baseline-residual',loaded=len(mapped),new_parameters=sorted(missing),initial_residual_outputs_zero=True)
