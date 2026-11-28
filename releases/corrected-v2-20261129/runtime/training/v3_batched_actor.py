"""Vectorized conditional three-head actor, adapted from the v2 batch path."""
import math
import numpy as np
import torch
from coc_battle.unified_actions import PROTOCOL,FIELDS,candidates,resolve
from coc_battle.v3_positions import ENCODING,tile_mask,offset_masks


def batch_actor(self,observations,actions=None,*,greedy=False,generators=None):
    from coc_battle.unified_actions import matching
    b=len(observations)
    if actions is not None:
        for o,a in zip(observations,actions):
            if a.get('position_encoding')!=ENCODING:raise ValueError('v3 coordinate encoding required')
            resolve(o,a)
    if not b or (actions is not None and len(actions)!=b):raise ValueError('Empty/misaligned batch')
    if generators is not None and len(generators)!=b:raise ValueError('One generator per episode')
    observation_key=tuple(id(o) for o in observations)
    memory,valid=self.memory_batch(observations);prefixes=[[] for _ in observations];chosen=[[] for _ in observations]
    lp=memory[:,0,0]*0;entropy=lp
    while True:
        active=[];options=[]
        for i,o in enumerate(observations):
            opts=candidates(o,chosen[i])
            if opts:active.append(i);options.append(opts)
        if not active:break
        indices=torch.tensor(active,device=self.device);flat=[t for opts in options for t in opts]
        encoded=self.token_embeddings(flat);sizes=[len(v) for v in options];n=max(sizes)
        dest=torch.tensor([i*n+j for i,size in enumerate(sizes) for j in range(size)],device=self.device)
        keys=encoded.new_zeros(len(active)*n,self.config.width).index_copy(0,dest,encoded).reshape(len(active),n,-1)
        ctx=self.context_batch(memory[indices],valid[indices],[prefixes[i] for i in active],[FIELDS.index(v[0]['field']) for v in options])
        logits=self.choice_head(ctx[:,None],keys)
        mask=torch.arange(n,device=self.device)[None]<torch.tensor(sizes,device=self.device)[:,None]
        selected=None
        if actions is not None:
            selected=[]
            for i,opts in zip(active,options):
                saved=actions[i]['choices'][len(chosen[i])]
                ix=next((j for j,t in enumerate(opts) if (t['field'],t['value'])==(saved['field'],saved['value'])),None)
                if ix is None:raise ValueError('Masked replay choice')
                selected.append(ix)
        ix,p,e=self.sample_indices(logits.masked_fill(~mask,-torch.inf),sizes=sizes,selected=selected,greedy=greedy,
                                   generators=None if generators is None else [generators[i] for i in active])
        lp=lp.index_add(0,indices,p);entropy=entropy.index_add(0,indices,e)
        exported=selected if selected is not None else ix.detach().cpu().tolist()
        picked=keys[torch.arange(len(active),device=self.device),ix]
        for j,(i,k) in enumerate(zip(active,exported)):chosen[i].append(options[j][k]);prefixes[i].append(picked[j])
    specs=[]
    for o,ts in zip(observations,chosen):
        leaves=matching(o,ts)
        if len(leaves)!=1:raise ValueError('Ambiguous signature')
        specs.append(leaves[0])
    qctx=self.context_batch(memory,valid,prefixes,[len(FIELDS)]*b)
    action_key=(observation_key,tuple(tuple((t['field'],t['value']) for t in ts) for ts in chosen))
    maximum=self.input_tensor(('v3-maximum',action_key),[s['maximum'] for s in specs],torch.long)
    waits=self.input_tensor(('v3-waits',action_key),[ts[0]['value']=='wait' for ts in chosen],torch.bool)
    qactive=[i for i,s in enumerate(specs) if s['field_active']['quantity']]
    counts=torch.ones(b,dtype=torch.long,device=self.device)
    if qactive:
        ai=torch.tensor(qactive,device=self.device);maxima=[specs[i]['maximum'] for i in qactive];n=max(maxima)
        values=torch.arange(1,n+1,device=self.device)[None].expand(len(ai),-1)
        keys=self.quantity_head.embeddings(values,maximum[ai,None],waits[ai,None])
        logits=(keys.float()*self.quantity_head.query(qctx[ai]).float()[:,None]).sum(-1)/math.sqrt(self.config.width)+self.quantity_head.bias(keys).float().squeeze(-1)
        logits=logits.masked_fill(values>maximum[ai,None],-torch.inf)
        selected=[actions[i]['quantity']-1 for i in qactive] if actions is not None else None
        if selected is not None and any(not 0<=k<m for k,m in zip(selected,maxima)):raise ValueError('Masked replay quantity')
        ix,p,e=self.sample_indices(logits,sizes=maxima,selected=selected,greedy=greedy,generators=None if generators is None else [generators[i] for i in qactive])
        counts=counts.index_copy(0,ai,ix+1);lp=lp.index_add(0,ai,p);entropy=entropy.index_add(0,ai,e)
    count_tokens=self.quantity_head.embeddings(counts,maximum,waits)
    for i in range(b):prefixes[i].append(count_tokens[i])
    spatial=[i for i,s in enumerate(specs) if s['field_active']['position']]
    cells=torch.zeros(b,dtype=torch.long,device=self.device);dx=cells.clone();dy=cells.clone()
    if spatial:
        si=torch.tensor(spatial,device=self.device)
        ctx=self.context_batch(memory[si],valid[si],[prefixes[i] for i in spatial],[len(FIELDS)+1]*len(spatial))
        position_key=(action_key,tuple(spatial))
        arrays=self.input_metadata(('v3-tiles',position_key),lambda:[np.flatnonzero(tile_mask(specs[i]['position_mask'])) for i in spatial])
        sizes=[len(v) for v in arrays];n=max(sizes)
        ids=np.zeros((len(si),n),np.int64)
        for j,c in enumerate(arrays):ids[j,:len(c)]=c
        cellids=self.input_tensor(('v3-cellids',position_key),ids,torch.long)
        features=self.position_features(memory,cellids,si)
        logits=(self.position_head.key(features).float()*self.position_head.query(ctx).float()[:,None]).sum(-1)/math.sqrt(self.config.width)+self.position_head.bias(features).float().squeeze(-1)
        mask=self.input_tensor(('v3-cell-mask',position_key),np.arange(n)[None]<np.asarray(sizes)[:,None],torch.bool)
        selected=None
        if actions is not None:
            selected=[]
            for i,a in zip(spatial,arrays):
                c=actions[i]['position']['cell'];k=int(np.searchsorted(a,c))
                if k>=len(a) or a[k]!=c:raise ValueError('Masked replay tile')
                selected.append(k)
        ix,p,e=self.sample_indices(logits.masked_fill(~mask,-torch.inf),sizes=sizes,selected=selected,greedy=greedy,generators=None if generators is None else [generators[i] for i in spatial])
        lp=lp.index_add(0,si,p);entropy=entropy.index_add(0,si,e)
        local=features[torch.arange(len(si),device=self.device),ix]
        chosen_cells=cellids[torch.arange(len(si),device=self.device),ix]
        cells=cells.index_copy(0,si,chosen_cells)
        ctx=self.position_head.offset_context(torch.cat((ctx,local),-1))
        # One synchronization per coordinate stage, not per scalar candidate.
        cell_values=[actions[i]['position']['cell'] for i in spatial] if actions is not None else chosen_cells.detach().cpu().tolist()
        x_key=(position_key,tuple(cell_values))
        xm=self.input_metadata(('v3-x-mask',x_key),lambda:np.stack([offset_masks(specs[i]['position_mask'],cell) for i,cell in zip(spatial,cell_values)]))
        xlogits=self.position_head.offset_x(ctx).masked_fill(~self.input_tensor(('v3-x-mask',x_key),xm,torch.bool),-torch.inf)
        # Compact legal offsets to preserve each episode's RNG stream regardless
        # of which other masks/padding appear in the batch.
        xarrays=self.input_metadata(('v3-x-indices',x_key),lambda:[np.flatnonzero(m) for m in xm]);xn=max(map(len,xarrays))
        xids=self.input_tensor(('v3-xids',x_key),np.stack([np.pad(a,(0,xn-len(a))) for a in xarrays]),torch.long)
        xvalid=self.input_tensor(('v3-x-valid',x_key),np.arange(xn)[None]<np.asarray([len(a) for a in xarrays])[:,None],torch.bool)
        xlogits=xlogits.gather(1,xids).masked_fill(~xvalid,-torch.inf)
        selected=None if actions is None else [int(np.searchsorted(a,actions[i]['position']['offset_x'])) for i,a in zip(spatial,xarrays)]
        j,p,e=self.sample_indices(xlogits,sizes=[len(a) for a in xarrays],selected=selected,greedy=greedy,generators=None if generators is None else [generators[i] for i in spatial])
        x=xids[torch.arange(len(si),device=self.device),j]
        lp=lp.index_add(0,si,p);entropy=entropy.index_add(0,si,e);dx=dx.index_copy(0,si,x)
        x_values=[actions[i]['position']['offset_x'] for i in spatial] if actions is not None else x.detach().cpu().tolist()
        y_key=(x_key,tuple(x_values))
        yarrays=self.input_metadata(('v3-y-indices',y_key),lambda:[np.flatnonzero(offset_masks(specs[i]['position_mask'],cell,xx)) for i,cell,xx in zip(spatial,cell_values,x_values)]);yn=max(map(len,yarrays))
        yids=self.input_tensor(('v3-yids',y_key),np.stack([np.pad(a,(0,yn-len(a))) for a in yarrays]),torch.long)
        ylogits=self.position_head.offset_y(torch.cat((ctx,self.position_head.x_embedding(x)),-1)).gather(1,yids)
        yvalid=self.input_tensor(('v3-y-valid',y_key),np.arange(yn)[None]<np.asarray([len(a) for a in yarrays])[:,None],torch.bool)
        ylogits=ylogits.masked_fill(~yvalid,-torch.inf)
        selected=None if actions is None else [int(np.searchsorted(a,actions[i]['position']['offset_y'])) for i,a in zip(spatial,yarrays)]
        j,p,e=self.sample_indices(ylogits,sizes=[len(a) for a in yarrays],selected=selected,greedy=greedy,generators=None if generators is None else [generators[i] for i in spatial])
        y=yids[torch.arange(len(si),device=self.device),j]
        lp=lp.index_add(0,si,p);entropy=entropy.index_add(0,si,e);dy=dy.index_copy(0,si,y)
    if actions is not None:
        for o,a in zip(observations,actions):resolve(o,a)
        return None,lp,entropy
    export=torch.stack((counts,cells,dx,dy,lp),1).detach().cpu().tolist();result=[]
    for ts,s,row in zip(chosen,specs,export):
        a=dict(protocol=PROTOCOL,position_encoding=ENCODING,choices=[dict(field=t['field'],value=t['value']) for t in ts],quantity=int(row[0]),
               position=dict(cell=int(row[1]),offset_x=int(row[2]),offset_y=int(row[3])),field_active=dict(s['field_active']))
        result.append((a,row[4],0.,None))
    return result,lp,entropy
