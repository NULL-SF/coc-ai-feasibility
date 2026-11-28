"""Current-state-only typed entity policy for draft and native combat.

One shared typed encoder and entity transformer are used for both phases. The
policy does not consume the legacy spatial grid or recurrent history.
"""
import numpy as np
from collections import OrderedDict
import torch
from torch import nn
from torch.distributions import Categorical
from coc_battle.entity_schema import type_vocabulary, registry_manifest
from coc_battle.spatial import COUNTS, KINDS, position_shape
from .entity_set_network import EntitySetNetwork
from .typed_entity_encoder import TypedEntityEncoder


class EntitySetBackbone(nn.Module):
    def __init__(self, width=64, heads=4, layers=2, query_chunk=2048):
        super().__init__()
        if width != 64: raise ValueError('Typed encoder currently outputs width 64')
        self.typed_encoder = TypedEntityEncoder(len(type_vocabulary())+1)
        self.set_network = EntitySetNetwork(width, heads, layers, query_chunk)
        self.operation_kind = nn.Embedding(len(KINDS), width)
        self.operation_phase = nn.Embedding(2, width)
        self.deduplicate_draft = False
        self._draft_world_cache=OrderedDict()

    @property
    def device(self): return self.typed_encoder.device

    def begin_training_inputs(self):
        self._input_cache={}
        self._action_cache={}
        self._input_cache_bytes=0
        self.typed_encoder.begin_training_inputs()

    def end_training_inputs(self):
        stats=self.typed_encoder.end_training_inputs()
        stats['backbone_tensor_bytes']=getattr(self,'_input_cache_bytes',0)
        self._input_cache=None
        self._action_cache=None
        self._input_cache_bytes=0
        return stats

    def encode(self, observations):
        if not getattr(self,'optimize_inputs',True):return self._encode_legacy(observations)
        batch=len(observations)
        if not batch:raise ValueError('Empty observation batch')
        cache=getattr(self,'_input_cache',None);key=tuple(id(o) for o in observations)
        entry=cache.get(key) if cache is not None else None
        if entry is None:
            roots=[];entity_sizes=[];operation_sizes=[];es=[];os=[];ed=[];od=[];kinds=[];phases=[]
            for obs in observations:
                payload=obs['typed_entities']
                expected={'draft':'coc-entity-set-draft-v2','battle':'coc-entity-set-battle-v2'}.get(obs.get('phase'))
                if expected is None or payload.get('schema')!=expected:raise ValueError('Entity set observation phase/schema mismatch')
                if payload.get('registry_hash')!=registry_manifest()['sha256']:raise ValueError('Entity registry mismatch')
                if len(payload['operations'])!=len(obs['resources']):raise ValueError('Operation alignment mismatch')
                local=list(payload['entities'])+list(payload['resources'])+[payload['context']]
                entity_sizes.append(len(local));operation_sizes.append(len(payload['operations']))
                roots.extend(local);roots.extend(payload['operations'])
            maxe=max(entity_sizes);maxa=max(operation_sizes);offset=0
            for i,(e,a,obs) in enumerate(zip(entity_sizes,operation_sizes,observations)):
                es.extend(range(offset,offset+e));ed.extend(range(i*maxe,i*maxe+e));offset+=e
                os.extend(range(offset,offset+a));od.extend(range(i*maxa,i*maxa+a));offset+=a
                kinds.extend(KINDS.index(r['kind']) for r in obs['resources']);phases.extend([int(obs['phase']=='battle')]*a)
            shapes={tuple(position_shape(o)) for o in observations if any(r['spatial'] for r in o['resources'])}
            if len(shapes)>1:raise ValueError('Mixed position grid shapes')
            shape=next(iter(shapes),None)
            indices=[]
            for obs in observations:
                for r in obs['resources']:
                    if r['spatial']:
                        if tuple(r['position_mask'].shape)!=shape:raise ValueError('Position shape mismatch')
                        indices.append(np.flatnonzero(r['position_mask']))
            cells=np.unique(np.concatenate(indices)).astype(np.int64) if indices else np.empty(0,dtype=np.int64)
            if shape:
                height,width=shape
                coordinates=np.stack(((cells%width+.5)/width,(cells//width+.5)/height),axis=1).astype(np.float32)
            else:coordinates=np.empty((0,2),dtype=np.float32)
            mask=np.zeros((batch,maxa,len(cells)),dtype=bool);spatial=np.zeros((batch,maxa),dtype=bool);bias=np.zeros((batch,maxa),dtype=np.float32)
            for i,obs in enumerate(observations):
                for j,r in enumerate(obs['resources']):
                    spatial[i,j]=r['spatial'];bias[i,j]=r.get('logit_bias',0.)
                    if r['spatial']:mask[i,j]=np.asarray(r['position_mask']).reshape(-1)[cells]
            emask=np.arange(maxe)[None,:]<np.asarray(entity_sizes)[:,None]
            omask=np.arange(maxa)[None,:]<np.asarray(operation_sizes)[:,None]
            raw=dict(es=np.asarray(es),ed=np.asarray(ed),os=np.asarray(os),od=np.asarray(od),kinds=np.asarray(kinds),phases=np.asarray(phases),
                     emask=emask,omask=omask,coords=coordinates,mask=mask,spatial=spatial,bias=bias)
            tensors={k:torch.as_tensor(v,device=self.device) for k,v in raw.items()}
            size=sum(t.numel()*t.element_size() for t in tensors.values())
            prepared=(roots,maxe,maxa,cells,shape,tensors)
            if cache is not None and self._input_cache_bytes+size<=128*1024**2:
                cache[key]=(tuple(observations),prepared);self._input_cache_bytes+=size
        else:prepared=entry[1]
        roots,maxe,maxa,cells,shape,t=prepared
        embeddings=self.typed_encoder(roots)
        entity=embeddings.new_zeros(batch*maxe,64).index_copy(0,t['ed'],embeddings[t['es']]).reshape(batch,maxe,64)
        op=embeddings[t['os']]+self.operation_kind(t['kinds'])+self.operation_phase(t['phases'])
        operations=embeddings.new_zeros(batch*maxa,64).index_copy(0,t['od'],op).reshape(batch,maxa,64)
        logits,op,summary=self.set_network(entity,t['emask'],operations,t['omask'],t['coords'],t['mask'],t['spatial'],
            return_features=True,operation_bias=t['bias'])
        return logits,op,summary,cells,t['coords'],shape

    def _encode_legacy(self, observations):
        batch = len(observations)
        if not batch: raise ValueError('Empty observation batch')
        roots=[]; entity_sizes=[]; operation_sizes=[]
        for obs in observations:
            payload=obs['typed_entities']
            expected={'draft':'coc-entity-set-draft-v2','battle':'coc-entity-set-battle-v2'}.get(obs.get('phase'))
            if expected is None or payload.get('schema')!=expected:
                raise ValueError('Entity set observation phase/schema mismatch')
            if payload.get('registry_hash') != registry_manifest()['sha256']:
                raise ValueError('Entity registry mismatch')
            if len(payload['operations']) != len(obs['resources']):
                raise ValueError('Operation alignment mismatch')
            local=list(payload['entities'])+list(payload['resources'])+[payload['context']]
            entity_sizes.append(len(local));roots.extend(local)
            operation_sizes.append(len(payload['operations']));roots.extend(payload['operations'])
        # Draft terrain is immutable during each plan. Convert its roots once,
        # then reuse the existing inference-only, parameter-versioned encoder
        # cache; differentiable replay always follows the original full path.
        cache_world=(not torch.is_grad_enabled() and all(o['phase']=='draft' and
                     isinstance(o['typed_entities']['entities'],list) and
                     (not o['typed_entities']['entities'] or isinstance(o['typed_entities']['entities'][0],dict)) for o in observations))
        if cache_world:
            from .typed_entity_tensorizer import numeric_payload
            from coc_battle.entity_observation import node
            worlds=[];dynamic=[];world_lengths=[];dynamic_lengths=[]
            for obs in observations:
                payload=obs['typed_entities'];world=payload['entities'];key=id(world)
                cached=self._draft_world_cache.get(key)
                if cached is None or cached[0] is not world:
                    converted=numeric_payload(dict(entities=world,resources=[],operations=[],context=node(kind='context')))['entities']
                    self._draft_world_cache[key]=(world,converted)
                    if len(self._draft_world_cache)>512:self._draft_world_cache.popitem(last=False)
                else:
                    self._draft_world_cache.move_to_end(key);converted=cached[1]
                worlds.extend(converted);world_lengths.append(len(converted))
                local=list(payload['resources'])+[payload['context']]+list(payload['operations'])
                dynamic.extend(local);dynamic_lengths.append(len(local))
            encoded_world=self.typed_encoder(worlds);encoded_dynamic=self.typed_encoder(dynamic)
            parts=[];wi=di=0
            for nw,nd in zip(world_lengths,dynamic_lengths):
                parts.extend((encoded_world[wi:wi+nw],encoded_dynamic[di:di+nd]));wi+=nw;di+=nd
            embeddings=torch.cat(parts,dim=0)
        else:
            embeddings=self.typed_encoder(roots)
        entity=embeddings.new_zeros((batch,max(entity_sizes),64))
        operations=embeddings.new_zeros((batch,max(operation_sizes),64))
        emask=torch.zeros(entity.shape[:2],dtype=torch.bool,device=self.device)
        omask=torch.zeros(operations.shape[:2],dtype=torch.bool,device=self.device)
        offset=0
        for i,(e,a) in enumerate(zip(entity_sizes,operation_sizes)):
            entity[i,:e]=embeddings[offset:offset+e];offset+=e
            operations[i,:a]=embeddings[offset:offset+a];offset+=a
            kinds=torch.tensor([KINDS.index(r['kind']) for r in observations[i]['resources']],device=self.device)
            phase=torch.full((a,),int(observations[i]['phase']=='battle'),dtype=torch.long,device=self.device)
            operations[i,:a]=operations[i,:a]+self.operation_kind(kinds)+self.operation_phase(phase)
            emask[i,:e]=True;omask[i,:a]=True
        shapes={tuple(position_shape(o)) for o in observations if any(r['spatial'] for r in o['resources'])}
        if len(shapes)>1: raise ValueError('Mixed position grid shapes')
        shape=next(iter(shapes),None)
        valid_cells=set()
        for obs in observations:
            for r in obs['resources']:
                if r['spatial']:
                    if tuple(r['position_mask'].shape)!=shape: raise ValueError('Position shape mismatch')
                    valid_cells.update(np.flatnonzero(r['position_mask']).tolist())
        cells=np.array(sorted(valid_cells),dtype=np.int64)
        if shape:
            height,width=shape
            coordinates=np.stack(((cells%width+.5)/width,(cells//width+.5)/height),axis=1).astype(np.float32)
        else:coordinates=np.empty((0,2),dtype=np.float32)
        mask=np.zeros((batch,max(operation_sizes),len(cells)),dtype=bool)
        spatial=np.zeros((batch,max(operation_sizes)),dtype=bool)
        bias=np.zeros((batch,max(operation_sizes)),dtype=np.float32)
        for i,obs in enumerate(observations):
            for j,r in enumerate(obs['resources']):
                spatial[i,j]=r['spatial'];bias[i,j]=r.get('logit_bias',0.)
                if r['spatial']:mask[i,j]=np.asarray(r['position_mask']).reshape(-1)[cells]
        coords=torch.as_tensor(coordinates,device=self.device)
        logits,op,summary=self.set_network(entity,emask,operations,omask,coords,
            torch.as_tensor(mask,device=self.device),torch.as_tensor(spatial,device=self.device),
            return_features=True,operation_bias=torch.as_tensor(bias,device=self.device))
        return logits,op,summary,cells,coords,shape


class EntitySetHead(nn.Module):
    def __init__(self, backbone, *, native_positions=False):
        super().__init__();object.__setattr__(self,'backbone',backbone)
        self.recurrent=False;self.native_positions=native_positions
        self.value=nn.Linear(64,1)
        self.conditional=nn.Sequential(nn.Linear(64*3,128),nn.SiLU())
        self.count=nn.Linear(128,len(COUNTS))
        self.offset_x=nn.Linear(128,256)
        self.x_embedding=nn.Embedding(256,16)
        self.offset_y=nn.Linear(144,256)

    @property
    def device(self):return self.backbone.device

    def _distributions(self,observations,actions=None,greedy=False,generators=None):
        logits,op,summary,cells,coords,shape=self.backbone.encode(observations)
        b,a,k=logits.shape;dist=Categorical(logits=logits.flatten(1),validate_args=False)
        cache=getattr(self.backbone,'_action_cache',None)
        cache_key=(id(self),tuple(id(o) for o in observations),tuple(id(v) for v in actions)) if actions is not None else None
        replay=cache.get(cache_key) if cache is not None and cache_key is not None else None
        if actions is None:
            if greedy:choices=dist.logits.argmax(-1)
            elif generators is None:choices=dist.sample()
            else:choices=torch.stack([torch.multinomial(dist.probs[i],1,generator=g)[0] for i,g in enumerate(generators)])
            indices=choices.div(k,rounding_mode='floor');pos=choices%k
            selected_idx,selected_pos=torch.stack((indices,pos)).detach().cpu().tolist()
            result=[]
            for i,(ri,pi) in enumerate(zip(selected_idx,selected_pos)):
                action={'resource':ri}
                if observations[i]['resources'][ri]['spatial']:action['cell']=int(cells[pi])
                result.append(action)
        elif replay is not None:
            result,selected_idx,selected_pos,indices,pos,choices=replay['selection']
        else:
            result=[dict(v) for v in actions];selected_idx=[v['resource'] for v in result]
            index={int(cell):i for i,cell in enumerate(cells)}
            selected_pos=[]
            for obs,action in zip(observations,result):
                r=obs['resources'][action['resource']]
                if r['spatial']:
                    cell=action.get('cell')
                    if cell not in index or not np.asarray(r['position_mask']).reshape(-1)[cell]:raise ValueError('Invalid replay position')
                    selected_pos.append(index[cell])
                else:selected_pos.append(k-1)
            indices=torch.tensor(selected_idx,device=self.device);pos=torch.tensor(selected_pos,device=self.device)
            choices=indices*k+pos
        logp=dist.log_prob(choices);entropy=dist.entropy()
        selected=[o['resources'][i] for o,i in zip(observations,selected_idx)]
        position=summary.new_zeros((b,64))
        spatial_indices=replay['spatial_indices'] if replay is not None else [i for i,r in enumerate(selected) if r['spatial']]
        if spatial_indices:
            si=replay['si'] if replay is not None else torch.tensor(spatial_indices,device=self.device)
            pi=replay['pi'] if replay is not None else torch.tensor([selected_pos[i] for i in spatial_indices],device=self.device)
            position=position.index_copy(0,si,self.backbone.set_network.position_features(coords[pi]))
        batch_indices=replay['batch_indices'] if replay is not None else torch.arange(b,device=self.device)
        context=self.conditional(torch.cat((op[batch_indices,indices],summary,position),-1))
        masks=replay['masks'] if replay is not None else torch.tensor([r['count_mask'] for r in selected],dtype=torch.bool,device=self.device)
        count=Categorical(logits=self.count(context).masked_fill(~masks,-torch.inf),validate_args=False)
        def pick(d):
            if greedy:return d.logits.argmax(-1)
            if generators is None:return d.sample()
            return torch.stack([torch.multinomial(d.probs[i],1,generator=g)[0] for i,g in enumerate(generators)])
        chosen_count=pick(count) if actions is None else (replay['count'] if replay is not None else torch.tensor([v['count_index'] for v in result],device=self.device))
        logp=logp+count.log_prob(chosen_count);entropy=entropy+count.entropy()
        if actions is None:
            exported=chosen_count[:,None]
        if self.native_positions and spatial_indices:
            sub=context[si]
            xd=Categorical(logits=self.offset_x(sub),validate_args=False)
            if actions is None:
                if greedy:dx=xd.logits.argmax(-1)
                elif generators is None:dx=xd.sample()
                else:dx=torch.stack([torch.multinomial(xd.probs[j],1,generator=generators[i])[0] for j,i in enumerate(spatial_indices)])
            else:dx=replay['dx'] if replay is not None else torch.tensor([result[i]['offset_x'] for i in spatial_indices],device=self.device)
            yd=Categorical(logits=self.offset_y(torch.cat((sub,self.x_embedding(dx)),-1)),validate_args=False)
            if actions is None:
                if greedy:dy=yd.logits.argmax(-1)
                elif generators is None:dy=yd.sample()
                else:dy=torch.stack([torch.multinomial(yd.probs[j],1,generator=generators[i])[0] for j,i in enumerate(spatial_indices)])
            else:dy=replay['dy'] if replay is not None else torch.tensor([result[i]['offset_y'] for i in spatial_indices],device=self.device)
            logp=logp.index_add(0,si,xd.log_prob(dx)+yd.log_prob(dy))
            entropy=entropy.index_add(0,si,xd.entropy()+yd.entropy())
            if actions is None:
                offsets=torch.zeros((b,2),dtype=torch.long,device=self.device).index_copy(0,si,torch.stack((dx,dy),1))
                exported=torch.cat((exported,offsets),1)
        if actions is None:
            for i,row in enumerate(exported.detach().cpu().tolist()):
                result[i]['count_index']=row[0]
                if len(row)>1 and i in spatial_indices:result[i].update(offset_x=row[1],offset_y=row[2])
        elif cache is not None and replay is None:
            entry=dict(selection=(result,selected_idx,selected_pos,indices,pos,choices),masks=masks,count=chosen_count,
                       observations=tuple(observations),actions=tuple(actions),spatial_indices=spatial_indices,batch_indices=batch_indices)
            if spatial_indices:entry.update(si=si,pi=pi)
            if self.native_positions and spatial_indices:entry.update(dx=dx,dy=dy)
            cache[cache_key]=entry
        values=self.value(summary).squeeze(-1)
        return result,logp,values,entropy

    @torch.no_grad()
    def act_batch(self, observations, hiddens=None, *, greedy=False, generators=None, static_draft=None):
        if static_draft is not None:raise ValueError('Static draft caching not supported')
        actions,lp,value,_=self._distributions(observations,greedy=greedy,generators=generators)
        scalars=torch.stack((lp,value),1).cpu().tolist()
        return [(a,p,v,None) for a,(p,v) in zip(actions,scalars)]

    @torch.no_grad()
    def act(self,obs,hidden=None,*,greedy=False):return self.act_batch([obs],[hidden],greedy=greedy)[0]

    def evaluate_batch(self,observations,actions):
        _,lp,value,entropy=self._distributions(observations,actions=actions)
        return lp,value,entropy


class EntitySetPolicy(nn.Module):
    def __init__(self, *, native_positions=True, layers=2, query_chunk=2048):
        super().__init__()
        self.backbone=EntitySetBackbone(layers=layers,query_chunk=query_chunk)
        self.draft=EntitySetHead(self.backbone)
        self.combat=EntitySetHead(self.backbone,native_positions=native_positions)

    @property
    def device(self):return self.backbone.device

    def parameter_counts(self):
        return dict(shared=sum(p.numel() for p in self.backbone.parameters()),
                    draft_head=sum(p.numel() for p in self.draft.parameters()),
                    combat_head=sum(p.numel() for p in self.combat.parameters()),
                    total=sum(p.numel() for p in self.parameters()))
