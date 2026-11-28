"""TRAIN-only tactical references, separate from on-policy PPO probabilities."""
from .spatial_models import resize_position_logits
from coc_battle.spatial import position_shape
import math
import numpy as np
import torch
from torch.distributions import Categorical
from coc_battle.spatial import SIZE,KINDS


def action_components(head,observations,actions,hidden,maps,*,diagnostics=True):
    """Expose existing conditional heads for supervised, per-part diagnosis."""
    sizes=[len(o['resources']) for o in observations]
    resources=[r for o in observations for r in o['resources']]
    tensor=head._tensor
    items=head.item_encoder(torch.cat((head.backbone.type_embeddings(resources),tensor([r['features'] for r in resources])),-1))
    kinds=tensor([KINDS.index(r['kind']) for r in resources],torch.long)
    encoded=head.resource_encoder(torch.cat((items,head.kind_embedding(kinds)),-1))
    owners=tensor([i for i,n in enumerate(sizes) for _ in range(n)],torch.long)
    slots=tensor([j for n in sizes for j in range(n)],torch.long)
    encoded=head._resource_context(encoded,maps,sizes,owners,slots)
    joint=torch.cat((hidden[owners],encoded),-1)
    logits=torch.full((len(observations),max(sizes)),-1e9,device=head.device)
    logits[owners,slots]=head.resource_head(joint).squeeze(-1)+tensor([r.get('logit_bias',0.) for r in resources])
    resource=Categorical(logits=head.adjust_resource_logits(logits,hidden,observations))
    chosen=[a['resource'] for a in actions];selected=[o['resources'][i] for o,i in zip(observations,chosen)]
    indices=tensor([offset+i for offset,i in zip(np.cumsum([0]+sizes[:-1]),chosen)],torch.long)
    sj=joint[indices]
    count_mask=tensor([r['count_mask'] for r in selected],torch.bool)
    count=Categorical(logits=head.count_head(sj).masked_fill(~count_mask,-1e9))
    masks=np.stack([np.asarray(r['position_mask']).reshape(-1) if r['spatial'] else np.ones(math.prod(position_shape(observations[0])),dtype=bool) for r in selected])
    cell_logits=(maps*head.cell_query(sj)[:,:,None,None]).sum(1)/math.sqrt(head.backbone.map_channels)+head.cell_bias(maps)[:,0]
    cell_logits=resize_position_logits(cell_logits,position_shape(observations[0]))
    cell=Categorical(logits=cell_logits.flatten(1).masked_fill(~tensor(masks,torch.bool),-1e9))
    ci=tensor([a['count_index'] for a in actions],torch.long);xy=tensor([a.get('cell',0) for a in actions],torch.long)
    spatial=tensor([r['spatial'] for r in selected],torch.bool)
    result=dict(resource_logp=resource.log_prob(tensor(chosen,torch.long)),count_logp=count.log_prob(ci),
                cell_logp=torch.where(spatial,cell.log_prob(xy),0.),spatial=spatial,kinds=[r['kind'] for r in selected])
    if head.native_positions:
        fine_logp,_=head.position_offsets.replay(sj,maps,xy,position_shape(observations[0]),actions,spatial)
        result['cell_logp']=result['cell_logp']+fine_logp
    if diagnostics:
        width=position_shape(observations[0])[-1]
        pred=cell.logits.argmax(-1)
        distance=((pred%width-xy%width).float().square()+(pred//width-xy//width).float().square()).sqrt()
        kind_grid=torch.full_like(logits,-1,dtype=torch.long);kind_grid[owners,slots]=kinds
        predicted_resource=resource.logits.argmax(-1)
        result.update(resource_correct=predicted_resource==tensor(chosen,torch.long),
                      resource_kind_correct=kind_grid.gather(1,predicted_resource[:,None])[:,0]==tensor([KINDS.index(r['kind']) for r in selected],torch.long),
                      count_correct=count.logits.argmax(-1)==ci,count_choice=count_mask.sum(1)>1,
                      cell_correct=pred==xy,cell_distance=distance/observations[0].get("position_subdivisions",1))
    return result



def imitation_windows(head,trajectories,window_size=16,*,diagnostics=True):
    """Preserve ordered GRU context; detach only at ordinary TBPTT boundaries."""
    hidden=torch.zeros(len(trajectories),head.hidden_size,device=head.device)
    maximum=max(len(t) for t in trajectories)
    for start in range(0,maximum,window_size):
        lengths=[min(window_size,max(0,len(t)-start)) for t in trajectories]
        offsets=[];obs=[]
        for steps,n in zip(trajectories,lengths):offsets.append(len(obs));obs.extend(s['observation'] for s in steps[start:start+n])
        fused,maps=head.backbone.forward_batch(obs);parts=[]
        for tick in range(max(lengths)):
            active=[i for i,n in enumerate(lengths) if tick<n];owners=head._tensor(active,torch.long)
            indices=head._tensor([offsets[i]+tick for i in active],torch.long)
            steps=[trajectories[i][start+tick] for i in active]
            current=head.memory(fused[indices],hidden[owners]) if head.recurrent else fused[indices]
            part=action_components(head,[s['observation'] for s in steps],[s['action'] for s in steps],current,maps[indices],diagnostics=diagnostics)
            hidden=hidden.index_copy(0,owners,current);parts.append(part)
        yield {key:sum((p[key] for p in parts),[]) if key=='kinds' else torch.cat([p[key] for p in parts]) for key in parts[0]}
        hidden=hidden.detach()
