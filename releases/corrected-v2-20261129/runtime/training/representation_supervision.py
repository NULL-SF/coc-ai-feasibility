"""Supervised decision learning with a fixed spatial-policy reference.

No simulation gradients or changed rewards. Resource/count targets come from
native TRAIN winners; spatial KL preserves the original policy instead of
forcing one arbitrarily selected winning coordinate at every state.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from coc_battle.spatial import KINDS

def configure_learning(model,mode):
    if mode not in ('fusion-memory','full-backbone'):raise ValueError(mode)
    for p in model.parameters():p.requires_grad_(True)
    if mode=='fusion-memory':
        for p in model.backbone.parameters():p.requires_grad_(False)
        for p in model.backbone.fusion.parameters():p.requires_grad_(True)
    for head in (model.draft,model.combat):
        head.value.requires_grad_(False)
        head.cell_query.requires_grad_(False)
        head.cell_bias.requires_grad_(False)

def decision_losses(head,observations,actions,hidden,maps,reference=None):
    sizes=[len(o['resources']) for o in observations];resources=[r for o in observations for r in o['resources']];device=head.device
    owner=head._tensor([i for i,n in enumerate(sizes) for _ in range(n)],torch.long);slots=head._tensor([j for n in sizes for j in range(n)],torch.long)
    item=head.item_encoder(torch.cat((head.backbone.type_embeddings(resources),head._tensor([r['features'] for r in resources])),-1));kinds=head._tensor([KINDS.index(r['kind']) for r in resources],torch.long);encoded=head.resource_encoder(torch.cat((item,head.kind_embedding(kinds)),-1));encoded=head._resource_context(encoded,maps,sizes,owner,slots);joint=torch.cat((hidden[owner],encoded),-1)
    logits=hidden.new_full((len(observations),max(sizes)),-1e9);logits[owner,slots]=head.resource_head(joint).squeeze(-1);chosen=head._tensor([a['resource'] for a in actions],torch.long);resource=F.cross_entropy(logits,chosen,reduction='none')
    offsets=np.cumsum([0]+sizes[:-1]).tolist();indices=head._tensor([n+a['resource'] for n,a in zip(offsets,actions)],torch.long);selected=joint[indices];rows=[o['resources'][a['resource']] for o,a in zip(observations,actions)];count_logits=head.count_head(selected).masked_fill(~head._tensor([r['count_mask'] for r in rows],torch.bool),-1e9);count=F.cross_entropy(count_logits,head._tensor([a['count_index'] for a in actions],torch.long),reduction='none');kl=resource.new_zeros(len(observations))
    if reference is not None:
        spatial=[i for i,r in enumerate(rows) if r['spatial']]
        if spatial:
            ii=head._tensor(spatial,torch.long);logit=(maps[ii]*head.cell_query(selected[ii])[:,:,None,None]).sum(1)/math.sqrt(head.backbone.map_channels)+head.cell_bias(maps[ii])[:,0];mask=np.stack([np.asarray(rows[i]['position_mask']).reshape(-1) for i in spatial]);current=F.log_softmax(logit.flatten(1).masked_fill(~head._tensor(mask,torch.bool),-1e9),-1);old=reference[ii];loss=(old.exp()*(old-current)).sum(-1).clamp_min(0.);kl=kl.index_copy(0,ii,loss)
    return resource,count,kl

def phase_backward(head,trajectories,reference=None,window_size=16):
    batch=len(trajectories);hidden=torch.zeros(batch,256,device=head.device);maximum=max(map(len,trajectories));totals=torch.zeros(3,device=head.device)
    for start in range(0,maximum,window_size):
        lengths=[min(window_size,max(0,len(t)-start)) for t in trajectories];offsets=[];observations=[]
        for t,length in zip(trajectories,lengths):offsets.append(len(observations));observations.extend(s['observation'] for s in t[start:start+length])
        fused,maps=head.backbone.forward_batch(observations);terms=[]
        for tick in range(max(lengths)):
            active=[i for i,n in enumerate(lengths) if tick<n];owners=head._tensor(active,torch.long);indices=head._tensor([offsets[i]+tick for i in active],torch.long);steps=[trajectories[i][start+tick] for i in active];current=head.memory(fused[indices],hidden[owners]);hidden=hidden.index_copy(0,owners,current);old=reference[head._tensor([s['reference_index'] for s in steps],torch.long)] if reference is not None else None
            parts=decision_losses(head,[s['observation'] for s in steps],[s['action'] for s in steps],current,maps[indices],old);weights=current.new_tensor([1/(2*batch*len(trajectories[i])) for i in active]);weighted=torch.stack([(v*weights).sum() for v in parts]);terms.append(weighted.sum());totals+=weighted.detach()
        torch.stack(terms).sum().backward();hidden=hidden.detach()
    return totals
