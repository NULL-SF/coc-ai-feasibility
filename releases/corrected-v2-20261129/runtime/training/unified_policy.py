"""One actor, one entity backbone/decoder, exactly three conditional heads.

No value head, recurrent history, phase-specific actor, or hidden engine state.
The policy likelihood is the joint probability of a complete draft action or
battle action; each complete battle action advances one native tick.
"""
from dataclasses import dataclass,asdict
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from coc_battle.entity_schema import type_vocabulary,registry_manifest
from coc_battle.unified_actions import PROTOCOL,OPERATIONS,FIELDS,candidates,resolve,manifest
from .typed_entity_encoder import TypedEntityEncoder


def policy_from_manifest(saved_manifest):
    """Construct the exact recorded network; never guess from protocol alone."""
    if saved_manifest.get('network_version') in ('set-spatial-v3-parallel','set-spatial-v3-parallel-flat','entity-v3-parallel','entity-v3-parallel-flat'):
        from .unified_parallel_policy import UnifiedParallelPolicy
        from .unified_v3_policy import UnifiedV3Config
        contract='operation-balanced-hierarchical-v1' if saved_manifest['network_version'] in ('set-spatial-v3-parallel','entity-v3-parallel') else 'flat-candidates-uniform-coordinates-v1'
        model=UnifiedParallelPolicy(UnifiedV3Config(**saved_manifest['architecture']),probability_contract=contract,
            head_initialization=saved_manifest.get('head_initialization','random-heads-v1'),
            wait_quantity_encoding=saved_manifest.get('wait_quantity_encoding','index 1..9 maps to actual 8*2**(index-1) tick features'))
    elif saved_manifest.get('network_version') in ('set-spatial-v3','set-spatial-v3-light'):
        from .unified_v3_policy import UnifiedV3Policy,UnifiedV3Config
        model=UnifiedV3Policy(UnifiedV3Config(**saved_manifest['architecture']))
    elif 'network_version' not in saved_manifest:
        model=UnifiedAttackPolicy(UnifiedPolicyConfig(**saved_manifest['architecture']))
    else:raise ValueError('Unknown unified network version')
    if model.checkpoint_manifest()!=saved_manifest:raise ValueError('Unified checkpoint manifest mismatch')
    return model


@dataclass(frozen=True)
class UnifiedPolicyConfig:
    width:int=128
    encoder_layers:int=3
    decoder_layers:int=2
    attention_heads:int=4
    feedforward:int=512
    position_chunk:int=1024


def mlp(inputs,width):return nn.Sequential(nn.Linear(inputs,2*width),nn.GELU(),nn.Linear(2*width,width))


class UnifiedBackbone(nn.Module):
    def __init__(self,config):
        super().__init__();d=config.width
        self.typed_encoder=TypedEntityEncoder(len(type_vocabulary())+1,width=d)
        self.phase=nn.Embedding(2,d);self.scene=nn.Parameter(torch.zeros(1,1,d))
        self.control=mlp(9,d)
        layer=nn.TransformerEncoderLayer(d,config.attention_heads,config.feedforward,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,config.encoder_layers,enable_nested_tensor=False)

    @property
    def device(self):return self.scene.device

    def forward(self,obs):
        payload=obs['typed_entities']
        if payload['registry_hash']!=registry_manifest()['sha256']:raise ValueError('Entity registry mismatch')
        roots=list(payload['entities'])+list(payload['resources'])+[payload['context']]
        entity=self.typed_encoder(roots)
        context=obs.get('context',{});remaining=context.get('remaining_seconds')
        # Values have explicit units and known bits. Association IDs are excluded.
        features=[float(obs['phase']=='battle'),obs.get('command_budget',0)/100,
                  context.get('clock',0)/16000,float('clock' in context),
                  (remaining or 0)/210,float(remaining is not None),float(context.get('preparation',False)),
                  context.get('super_troop_limit',0)/2,context.get('active_super_types',0)/2]
        scene=self.scene[0]+self.phase.weight[int(obs['phase']=='battle')]+self.control(entity.new_tensor(features))[None]
        return self.encoder(torch.cat((scene,entity),0)[None])


class ChoiceHead(nn.Module):
    def __init__(self,d):
        super().__init__();self.query=mlp(d,d);self.key=mlp(d,d);self.bias=nn.Linear(d,1)
        self.bias.bias.requires_grad_(False) # Common softmax shift; retain checkpoint slot.
    def forward(self,context,candidates):
        return (self.key(candidates).float()*self.query(context).float()).sum(-1)/math.sqrt(context.shape[-1])+self.bias(candidates).float().squeeze(-1)


class QuantityHead(nn.Module):
    def __init__(self,d):
        super().__init__();self.query=mlp(d,d);self.values=mlp(5,d);self.bias=nn.Linear(d,1)
        self.bias.bias.requires_grad_(False)
    def embeddings(self,values,maximum,wait):
        x=values.float();m=torch.as_tensor(maximum,device=x.device,dtype=x.dtype);w=torch.as_tensor(wait,device=x.device,dtype=x.dtype)
        return self.values(torch.stack((x/2048,torch.log1p(x)/math.log(2049),x/m,torch.ones_like(x)*m/2048,torch.ones_like(x)*w),-1))
    def forward(self,context,maximum,wait):
        values=torch.arange(1,maximum+1,device=context.device)
        keys=self.embeddings(values,maximum,wait)
        return (keys*self.query(context)).sum(-1)/math.sqrt(context.shape[-1])+self.bias(keys).squeeze(-1)


class PositionHead(nn.Module):
    def __init__(self,config):
        super().__init__();d=config.width;self.chunk=config.position_chunk
        self.coordinates=mlp(2,d);self.local_attention=nn.MultiheadAttention(d,config.attention_heads,batch_first=True)
        self.local_norm=nn.LayerNorm(d);self.query=mlp(d,d);self.key=mlp(d,d);self.bias=nn.Linear(d,1)
        self.bias.bias.requires_grad_(False)
        self.offset_context=mlp(2*d,d);self.offset_x=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,256))
        self.x_embedding=nn.Embedding(256,d)
        self.offset_y=nn.Sequential(nn.Linear(2*d,2*d),nn.GELU(),nn.Linear(2*d,256))
    def coarse(self,context,memory,mask):
        cells=np.flatnonzero(mask)
        if not len(cells):raise ValueError('No legal position')
        width=mask.shape[1]
        xy=context.new_tensor(np.stack(((cells%width+.5)/width,(cells//width+.5)/mask.shape[0]),-1))
        features=[]
        for start in range(0,len(cells),self.chunk):
            q=self.coordinates(xy[start:start+self.chunk])[None]
            local,_=self.local_attention(q,memory,memory,need_weights=False)
            features.append(self.local_norm(q+local)[0])
        local=torch.cat(features)
        logits=(self.key(local)*self.query(context)).sum(-1)/math.sqrt(context.shape[-1])+self.bias(local).squeeze(-1)
        return logits,local,cells


class UnifiedAttackPolicy(nn.Module):
    def __init__(self,config=None):
        super().__init__();self.config=config or UnifiedPolicyConfig();d=self.config.width
        if d%self.config.attention_heads:raise ValueError('Invalid attention width')
        self.backbone=UnifiedBackbone(self.config)
        self.fields=nn.Embedding(len(FIELDS)+3,d)
        self.operations=nn.Embedding(len(OPERATIONS),d);self.sources=nn.Embedding(2,d);self.modes=nn.Embedding(2,d)
        self.query=nn.Parameter(torch.zeros(1,1,d));self.prefix_norm=nn.LayerNorm(d)
        layer=nn.TransformerDecoderLayer(d,self.config.attention_heads,self.config.feedforward,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.decoder=nn.TransformerDecoder(layer,self.config.decoder_layers,norm=nn.LayerNorm(d))
        self.choice_head=ChoiceHead(d);self.quantity_head=QuantityHead(d);self.position_head=PositionHead(self.config)
        self.recurrent=False

    @property
    def device(self):return self.query.device

    def token_embeddings(self,tokens):
        if not tokens:return self.query.new_empty((0,self.config.width))
        encoded=self.backbone.typed_encoder([t['node'] for t in tokens])
        fields=torch.tensor([FIELDS.index(t['field']) for t in tokens],device=self.device)
        encoded=encoded+self.fields(fields)
        extra=torch.zeros_like(encoded)
        for field,embedding,lookup in (
            ('operation',self.operations,{v:i for i,v in enumerate(OPERATIONS)}),
            ('source',self.sources,{'army':0,'donated':1}),('mode',self.modes,{0:0,1:1})):
            indices=[i for i,t in enumerate(tokens) if t['field']==field]
            if indices:
                ix=torch.tensor(indices,device=self.device)
                values=torch.tensor([lookup[tokens[i]['value']] for i in indices],device=self.device)
                extra=extra.index_copy(0,ix,embedding(values))
        return self.prefix_norm(encoded+extra)

    def context(self,memory,prefix,field):
        # Prefix order is represented by learned field embeddings. Every query
        # sees only the already selected prefix; no future sampled field leaks.
        q=self.query[0]+self.fields.weight[field]
        tokens=torch.cat((torch.stack(prefix),q),0)[None] if prefix else q[None]
        n=tokens.shape[1];causal=torch.ones(n,n,dtype=torch.bool,device=self.device).triu(1)
        return self.decoder(tokens,memory,tgt_mask=causal)[0,-1]

    @staticmethod
    def pick(logits,selected=None,*,greedy=False,generator=None):
        if logits.dtype in (torch.float16,torch.bfloat16):logits=logits.float()
        if logits.ndim!=1 or not len(logits) or not torch.isfinite(logits).all():raise ValueError('Invalid candidate distribution')
        dist=Categorical(logits=logits)
        if selected is None:
            ix=logits.argmax() if greedy else torch.multinomial(dist.probs,1,generator=generator)[0]
        else:
            if type(selected) is not int or not 0<=selected<len(logits):raise ValueError('Masked replay field')
            ix=torch.tensor(selected,device=logits.device)
        return int(ix.detach()),dist.log_prob(ix),dist.entropy()

    def _single(self,obs,action=None,*,greedy=False,generator=None):
        if obs.get('protocol')!=PROTOCOL:raise ValueError('Incompatible observation protocol')
        if action is not None and action.get('position_encoding','half100-offset256-v1')!='half100-offset256-v1':raise ValueError('Legacy actor cannot replay network-v3 coordinates')
        memory=self.backbone(obs);prefix=[];chosen=[]
        lp=memory.sum()*0;entropy=lp
        while True:
            opts=candidates(obs,chosen)
            if not opts:break
            if action is None:selected=None
            else:
                if len(chosen)>=len(action.get('choices',[])):raise ValueError('Incomplete replay choice')
                saved=action['choices'][len(chosen)]
                selected=next((i for i,t in enumerate(opts) if (t['field'],t['value'])==(saved['field'],saved['value'])),None)
                if selected is None:raise ValueError('Masked replay choice')
            enc=self.token_embeddings(opts);ctx=self.context(memory,prefix,FIELDS.index(opts[0]['field']))
            ix,p,e=self.pick(self.choice_head(ctx,enc),selected,greedy=greedy,generator=generator)
            lp=lp+p;entropy=entropy+e;chosen.append(opts[ix]);prefix.append(enc[ix])
        # Resolve the signature independently of ignored dummy outputs.
        from coc_battle.unified_actions import matching
        matches=matching(obs,chosen)
        if len(matches)!=1:raise ValueError('Ambiguous signature')
        spec=matches[0];active=spec['field_active'];op=chosen[0]['value']
        qctx=self.context(memory,prefix,len(FIELDS))
        qlogits=self.quantity_head(qctx,spec['maximum'] if active['quantity'] else 1,op=='wait')
        if active['quantity']:
            ix,p,e=self.pick(qlogits,None if action is None else action['quantity']-1,greedy=greedy,generator=generator)
            n=ix+1;lp=lp+p;entropy=entropy+e
        else:n=1
        prefix.append(self.quantity_head.embeddings(memory.new_tensor([n]),spec['maximum'],op=='wait')[0])
        pctx=self.context(memory,prefix,len(FIELDS)+1)
        position=dict(cell=0,offset_x=0,offset_y=0)
        if active['position']:
            logits,local,cells=self.position_head.coarse(pctx,memory,spec['position_mask'])
            selected=None
            if action is not None:
                cell=action['position']['cell'];indices=np.flatnonzero(cells==cell)
                if len(indices)!=1:raise ValueError('Masked replay cell')
                selected=int(indices[0])
            ix,p,e=self.pick(logits,selected,greedy=greedy,generator=generator);lp=lp+p;entropy=entropy+e
            local_context=self.position_head.offset_context(torch.cat((pctx,local[ix]),-1))
            dx,p,e=self.pick(self.position_head.offset_x(local_context),None if action is None else action['position']['offset_x'],greedy=greedy,generator=generator);lp=lp+p;entropy=entropy+e
            dy,p,e=self.pick(self.position_head.offset_y(torch.cat((local_context,self.position_head.x_embedding.weight[dx]),-1)),None if action is None else action['position']['offset_y'],greedy=greedy,generator=generator);lp=lp+p;entropy=entropy+e
            position=dict(cell=int(cells[ix]),offset_x=dx,offset_y=dy)
        else:
            # A finite placeholder forward permits fixed three-module outputs;
            # irrelevant distributions are never sampled or added to the loss.
            self.position_head.offset_x(pctx)
        result=dict(protocol=PROTOCOL,choices=[dict(field=t['field'],value=t['value']) for t in chosen],quantity=n,position=position,field_active=dict(active))
        if action is not None:
            resolve(obs,action)
            if len(action['choices'])!=len(chosen):raise ValueError('Extra replay choice')
        return result,lp,entropy,chosen

    def _distribution(self,obs,action=None,*,greedy=False,generator=None):
        if obs['phase'] not in ('draft','battle'):raise ValueError('Actor called outside controllable phase')
        a,lp,entropy,_=self._single(obs,action,greedy=greedy,generator=generator)
        return a,lp,entropy

    def begin_training_inputs(self):
        self.backbone.typed_encoder.begin_training_inputs()
        self._input_tensors={};self._input_bytes=0;self._input_hits=0

    def end_training_inputs(self):
        stats=self.backbone.typed_encoder.end_training_inputs()
        stats.update(actor_tensor_bytes=getattr(self,'_input_bytes',0),actor_cache_hits=getattr(self,'_input_hits',0))
        self._input_tensors=None;self._input_bytes=0
        return stats

    def input_tensor(self,key,values,dtype=None):
        cache=getattr(self,'_input_tensors',None)
        if cache is not None and key in cache:
            self._input_hits+=1;return cache[key]
        t=torch.as_tensor(values,dtype=dtype,device=self.device)
        if cache is not None and self._input_bytes+t.numel()*t.element_size()<=128*1024**2:
            cache[key]=t;self._input_bytes+=t.numel()*t.element_size()
        return t

    def memory_batch(self,observations):
        sizes=[];roots=[];controls=[]
        for obs in observations:
            if obs.get('protocol')!=PROTOCOL or obs['phase'] not in ('draft','battle'):raise ValueError('Invalid unified observation')
            p=obs['typed_entities']
            if p['registry_hash']!=registry_manifest()['sha256']:raise ValueError('Entity registry mismatch')
            local=list(p['entities'])+list(p['resources'])+[p['context']];roots.extend(local);sizes.append(len(local))
            c=obs.get('context',{});r=c.get('remaining_seconds')
            controls.append([float(obs['phase']=='battle'),obs.get('command_budget',0)/100,c.get('clock',0)/16000,float('clock' in c),
                             (r or 0)/210,float(r is not None),float(c.get('preparation',False)),c.get('super_troop_limit',0)/2,c.get('active_super_types',0)/2])
        enc=self.backbone.typed_encoder(roots);b=len(sizes);n=max(sizes)
        key=tuple(id(o) for o in observations)
        destinations=[i*n+j for i,size in enumerate(sizes) for j in range(size)]
        dest=self.input_tensor(('dest',key),destinations,torch.long)
        entities=enc.new_zeros((b*n,self.config.width)).index_copy(0,dest,enc).reshape(b,n,-1)
        valid=self.input_tensor(('valid',key),np.arange(n)[None,:]<np.asarray(sizes)[:,None],torch.bool)
        control=self.input_tensor(('control',key),controls,enc.dtype)
        phase=self.input_tensor(('phase',key),[int(o['phase']=='battle') for o in observations],torch.long)
        scene=self.backbone.scene.expand(b,-1,-1)+self.backbone.phase(phase)[:,None]+self.backbone.control(control)[:,None]
        memory=self.backbone.encoder(torch.cat((scene,entities),1),src_key_padding_mask=~torch.cat((torch.ones(b,1,dtype=torch.bool,device=self.device),valid),1))
        return memory,torch.cat((torch.ones(b,1,dtype=torch.bool,device=self.device),valid),1)

    def context_batch(self,memory,valid,prefixes,fields):
        from torch.nn.utils.rnn import pad_sequence
        query=self.query[0,0]+self.fields(torch.tensor(fields,device=self.device))
        seq=[torch.cat((torch.stack(p),query[i:i+1]),0) if p else query[i:i+1] for i,p in enumerate(prefixes)]
        tokens=pad_sequence(seq,batch_first=True);lengths=torch.tensor([len(s) for s in seq],device=self.device)
        n=tokens.shape[1];pad=torch.arange(n,device=self.device)[None]>=lengths[:,None]
        result=self.decoder(tokens,memory,tgt_mask=torch.ones(n,n,dtype=torch.bool,device=self.device).triu(1),
                            tgt_key_padding_mask=pad,memory_key_padding_mask=~valid)
        return result[torch.arange(len(seq),device=self.device),lengths-1]

    @staticmethod
    def sample_indices(logits,*,sizes=None,selected=None,greedy=False,generators=None):
        if logits.dtype in (torch.float16,torch.bfloat16):logits=logits.float()
        distribution=Categorical(logits=logits,validate_args=False)
        if selected is not None:
            ix=torch.tensor(selected,device=logits.device,dtype=torch.long)
        elif greedy:ix=logits.argmax(-1)
        elif generators is None:ix=distribution.sample()
        else:
            ix=torch.stack([torch.multinomial(distribution.probs[i,:sizes[i]] if sizes is not None else distribution.probs[i],1,generator=g)[0] for i,g in enumerate(generators)])
        return ix,distribution.log_prob(ix),distribution.entropy()

    def _batch(self,observations,actions=None,*,greedy=False,generators=None):
        from coc_battle.unified_actions import matching
        b=len(observations)
        if actions is not None and any(a.get('position_encoding','half100-offset256-v1')!='half100-offset256-v1' for a in actions):raise ValueError('Legacy actor cannot replay network-v3 coordinates')
        if not b or (actions is not None and len(actions)!=b):raise ValueError('Empty/misaligned batch')
        if generators is not None and len(generators)!=b:raise ValueError('One generator per episode')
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
        maximum=torch.tensor([s['maximum'] for s in specs],device=self.device)
        waits=torch.tensor([ts[0]['value']=='wait' for ts in chosen],device=self.device)
        qactive=[i for i,s in enumerate(specs) if s['field_active']['quantity']]
        counts=torch.ones(b,dtype=torch.long,device=self.device)
        if qactive:
            ai=torch.tensor(qactive,device=self.device);maxima=[specs[i]['maximum'] for i in qactive];n=max(maxima)
            values=torch.arange(1,n+1,device=self.device)[None].expand(len(ai),-1)
            keys=self.quantity_head.embeddings(values,maximum[ai,None],waits[ai,None])
            logits=(keys*self.quantity_head.query(qctx[ai])[:,None]).sum(-1)/math.sqrt(self.config.width)+self.quantity_head.bias(keys).squeeze(-1)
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
            arrays=[np.flatnonzero(specs[i]['position_mask']) for i in spatial];sizes=[len(v) for v in arrays];n=max(sizes)
            coords=np.zeros((len(si),n,2),np.float32);ids=np.zeros((len(si),n),np.int64)
            for j,(i,c) in enumerate(zip(spatial,arrays)):
                h,w=specs[i]['position_mask'].shape;coords[j,:len(c)]=np.stack(((c%w+.5)/w,(c//w+.5)/h),-1);ids[j,:len(c)]=c
            key=(tuple(id(observations[i]) for i in spatial),tuple(tuple((t['field'],t['value']) for t in chosen[i]) for i in spatial))
            xy=self.input_tensor(('xy',key),coords);cellids=self.input_tensor(('cells',key),ids,torch.long)
            features=[];query=self.position_head.query(ctx)
            scores=[]
            for start in range(0,n,self.position_head.chunk):
                q=self.position_head.coordinates(xy[:,start:start+self.position_head.chunk])
                local,_=self.position_head.local_attention(q,memory[si],memory[si],key_padding_mask=~valid[si],need_weights=False)
                local=self.position_head.local_norm(q+local);features.append(local)
                scores.append((self.position_head.key(local)*query[:,None]).sum(-1)/math.sqrt(self.config.width)+self.position_head.bias(local).squeeze(-1))
            features=torch.cat(features,1);logits=torch.cat(scores,1)
            mask=torch.arange(n,device=self.device)[None]<torch.tensor(sizes,device=self.device)[:,None]
            selected=None
            if actions is not None:
                selected=[]
                for i,a in zip(spatial,arrays):
                    c=actions[i]['position']['cell'];k=int(np.searchsorted(a,c))
                    if k>=len(a) or a[k]!=c:raise ValueError('Masked replay cell')
                    selected.append(k)
            ix,p,e=self.sample_indices(logits.masked_fill(~mask,-torch.inf),sizes=sizes,selected=selected,greedy=greedy,generators=None if generators is None else [generators[i] for i in spatial])
            lp=lp.index_add(0,si,p);entropy=entropy.index_add(0,si,e);local=features[torch.arange(len(si),device=self.device),ix]
            cells=cells.index_copy(0,si,cellids[torch.arange(len(si),device=self.device),ix])
            ctx=self.position_head.offset_context(torch.cat((ctx,local),-1))
            x,p,e=self.sample_indices(self.position_head.offset_x(ctx),selected=None if actions is None else [actions[i]['position']['offset_x'] for i in spatial],greedy=greedy,generators=None if generators is None else [generators[i] for i in spatial])
            lp=lp.index_add(0,si,p);entropy=entropy.index_add(0,si,e);dx=dx.index_copy(0,si,x)
            y,p,e=self.sample_indices(self.position_head.offset_y(torch.cat((ctx,self.position_head.x_embedding(x)),-1)),selected=None if actions is None else [actions[i]['position']['offset_y'] for i in spatial],greedy=greedy,generators=None if generators is None else [generators[i] for i in spatial])
            lp=lp.index_add(0,si,p);entropy=entropy.index_add(0,si,e);dy=dy.index_copy(0,si,y)
        if actions is not None:
            for o,a in zip(observations,actions):resolve(o,a)
            return None,lp,entropy
        export=torch.stack((counts,cells,dx,dy,lp),1).detach().cpu().tolist();result=[]
        for ts,s,row in zip(chosen,specs,export):
            a=dict(protocol=PROTOCOL,choices=[dict(field=t['field'],value=t['value']) for t in ts],quantity=int(row[0]),
                   position=dict(cell=int(row[1]),offset_x=int(row[2]),offset_y=int(row[3])),field_active=dict(s['field_active']))
            result.append((a,row[4],0.,None))
        return result,lp,entropy

    @torch.no_grad()
    def act(self,observation,hidden=None,*,greedy=False,generator=None):
        return self.act_batch([observation],greedy=greedy,generators=None if generator is None else [generator])[0]

    @torch.no_grad()
    def act_batch(self,observations,hiddens=None,*,greedy=False,generators=None,**kwargs):
        with self.compute_context():
            return self._batch(observations,greedy=greedy,generators=generators)[0]

    def evaluate_batch(self,observations,actions):
        with self.compute_context():
            _,lp,entropy=self._batch(observations,actions)
        return lp,torch.zeros_like(lp),entropy

    def compute_context(self):
        from contextlib import nullcontext
        precision=getattr(self,'compute_precision','fp32')
        if precision=='fp32':return nullcontext()
        if precision!='bf16':raise ValueError('Unknown model compute precision')
        return torch.autocast(self.device.type,dtype=torch.bfloat16)

    def checkpoint_manifest(self):
        return dict(protocol=manifest(),registry=registry_manifest(),architecture=asdict(self.config),actor_heads=['choice','quantity','position'])

    def parameter_counts(self):
        return {k:sum(p.numel() for p in getattr(self,k).parameters()) for k in ('backbone','decoder','choice_head','quantity_head','position_head')}|dict(total=sum(p.numel() for p in self.parameters()))
