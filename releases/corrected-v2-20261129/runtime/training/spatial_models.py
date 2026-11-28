"""Spatial entity-aware recurrent policies and conditional grid action heads."""
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .observation_transport import entity_arrays
from .public_combat_features import public_combat_features,FEATURE_SIZE
from coc_battle.attack_configuration import GLOBAL_SIZE as CONFIG_GLOBAL_SIZE, ITEM_SIZE as CONFIG_ITEM_SIZE
from coc_battle.spatial import (SIZE,CHANNELS,ENTITY_SIZE,ITEM_SIZE,GLOBAL_SIZE,KINDS,COUNTS,vocabulary,position_shape)


def resize_position_logits(logits, shape):
    """Preserve pretrained tile features while scoring the configured action grid."""
    if tuple(logits.shape[-2:])==tuple(shape):return logits
    return torch.nn.functional.interpolate(logits.reshape(-1,1,*logits.shape[-2:]),size=shape,mode='bilinear',align_corners=False).reshape(*logits.shape[:-2],*shape)

class Residual(nn.Module):
    def __init__(self,c):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.GroupNorm(8,c),nn.SiLU(),nn.Conv2d(c,c,3,padding=1),nn.GroupNorm(8,c))
    def forward(self,x):return torch.nn.functional.silu(x+self.net(x))

class MultiScaleMap(nn.Module):
    """48/24/12-cell encoder-decoder; returns a dense feature at every cell."""
    def __init__(self,channels,blocks):
        super().__init__()
        self.fine=nn.Sequential(nn.Conv2d(len(CHANNELS)+64,channels,3,padding=1),nn.GroupNorm(8,channels),nn.SiLU(),Residual(channels))
        self.down1=nn.Sequential(nn.Conv2d(channels,channels*2,3,stride=2,padding=1),nn.GroupNorm(8,channels*2),nn.SiLU(),Residual(channels*2))
        self.down2=nn.Sequential(nn.Conv2d(channels*2,channels*4,3,stride=2,padding=1),nn.GroupNorm(8,channels*4),nn.SiLU(),*[Residual(channels*4) for _ in range(blocks)])
        self.up1=nn.Sequential(nn.Conv2d(channels*6,channels*2,1),nn.SiLU(),Residual(channels*2))
        self.up2=nn.Sequential(nn.Conv2d(channels*3,channels,1),nn.SiLU(),Residual(channels))
    def forward(self,x):
        a=self.fine(x);b=self.down1(a);c=self.down2(b)
        b=self.up1(torch.cat((b,torch.nn.functional.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False)),1))
        return self.up2(torch.cat((a,torch.nn.functional.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)),1))

class GridAttention(nn.Module):
    """Global relations between 12x12 spatial tokens, fused into dense cells."""
    def __init__(self,channels):
        super().__init__()
        self.positions=nn.Parameter(torch.randn(1,144,channels)*.02)
        self.layers=nn.TransformerEncoder(nn.TransformerEncoderLayer(channels,8,channels*4,dropout=0.,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.fuse=nn.Conv2d(channels*2,channels,1)
    def forward(self,x):
        tokens=torch.nn.functional.adaptive_avg_pool2d(x,(12,12)).flatten(2).transpose(1,2)
        context=self.layers(tokens+self.positions).transpose(1,2).reshape(x.shape[0],x.shape[1],12,12)
        context=torch.nn.functional.interpolate(context,size=x.shape[-2:],mode='bilinear',align_corners=False)
        return x+self.fuse(torch.cat((x,context),1))

class SpatialBackbone(nn.Module):
    """One physical encoder shared by both phases; no phase memory or heads."""
    def __init__(self,*,map_channels=64,residual_blocks=2,architecture="baseline",public_combat_stats=False,public_directions=False,input_encoding="legacy"):
        super().__init__()
        if map_channels<8 or map_channels%8 or residual_blocks<1:raise ValueError('Invalid spatial backbone size')
        if architecture not in ("baseline","multiscale","entity-relations","grid-attention","grid-entity-cross","hybrid","patch-transformer"):raise ValueError(f"Unknown architecture: {architecture}")
        if input_encoding not in ("legacy","typed-entities-v1"):raise ValueError("Unknown input encoding")
        self.input_encoding=input_encoding
        self.typed_encoder=None
        self.architecture=architecture
        self.deduplicate_draft=False
        self.map_channels=map_channels
        self.types=nn.Embedding(len(vocabulary())+1,32)
        self.public_stats_encoder=nn.Sequential(nn.Linear(FEATURE_SIZE,64),nn.SiLU(),nn.Linear(64,32)) if public_combat_stats else None
        self.entity_encoder=nn.Sequential(nn.Linear(32+ENTITY_SIZE,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.direction_encoder=nn.Linear(3,64,bias=False) if public_directions else None
        if self.direction_encoder is not None:nn.init.zeros_(self.direction_encoder.weight)
        self.entity_queries=nn.Parameter(torch.randn(8,64)*.02)
        self.entity_attention=nn.MultiheadAttention(64,4,batch_first=True)
        self.item_encoder=nn.Sequential(nn.Linear(32+ITEM_SIZE,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.map_encoder=nn.Sequential(nn.Conv2d(len(CHANNELS)+64,map_channels,3,padding=1),nn.GroupNorm(8,map_channels),nn.SiLU(),*[Residual(map_channels) for _ in range(residual_blocks)])
        if architecture=="patch-transformer":
            from .patch_map_transformer import PatchMapTransformer
            self.map_encoder=PatchMapTransformer(len(CHANNELS)+64,map_channels)
        if architecture in ("multiscale","hybrid"):
            self.map_encoder=MultiScaleMap(map_channels,residual_blocks)
        if architecture in ("grid-attention","hybrid"):
            self.map_encoder=nn.Sequential(self.map_encoder,GridAttention(map_channels))
        self.entity_relations=None
        if architecture in ("entity-relations","hybrid"):
            self.entity_relations=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,256,dropout=0.,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.grid_entity_cross=None
        if architecture in ("grid-entity-cross","hybrid"):
            self.grid_entity_query=nn.Conv2d(len(CHANNELS),64,1)
            self.grid_entity_positions=nn.Parameter(torch.randn(1,144,64)*.02)
            self.grid_entity_cross=nn.MultiheadAttention(64,4,batch_first=True)
        # 6x6 spatial pooling preserves broad geometry for global decisions.
        self.map_pool=nn.Sequential(nn.AdaptiveAvgPool2d((6,6)),nn.Flatten(),nn.Linear(map_channels*6*6,256),nn.SiLU())
        self.global_encoder=nn.Sequential(nn.Linear(GLOBAL_SIZE,64),nn.SiLU())
        self.fusion=nn.Sequential(nn.Linear(256+8*64+64+64,256),nn.SiLU())
        # Additive input adapters start at zero, preserving legacy policies.
        with torch.random.fork_rng(devices=[]):
            self.configuration_item_encoder=nn.Linear(CONFIG_ITEM_SIZE,64,bias=False)
            self.configuration_global_encoder=nn.Linear(CONFIG_GLOBAL_SIZE,64,bias=False)
        nn.init.zeros_(self.configuration_item_encoder.weight)
        nn.init.zeros_(self.configuration_global_encoder.weight)
        if input_encoding=="typed-entities-v1":
            if public_combat_stats or public_directions:raise ValueError('Typed schema owns stats/direction encoding')
            from .typed_entity_encoder import TypedEntityEncoder
            from coc_battle.entity_schema import type_vocabulary
            self.typed_encoder=TypedEntityEncoder(len(type_vocabulary())+1)
            # New policies have no duplicate legacy feature/adapter path.
            self.types=None;self.entity_encoder=None;self.item_encoder=None
            self.configuration_item_encoder=None;self.configuration_global_encoder=None
            self.global_encoder=None

    def _load_from_state_dict(self,state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs):
        keys=[prefix+'configuration_item_encoder.weight',prefix+'configuration_global_encoder.weight']
        # Only this complete, known legacy omission is migrated. Other missing
        # parameters and shape mismatches still fail strict loading.
        if self.typed_encoder is None and not any(k in state_dict for k in keys):
            for name,key in zip(('configuration_item_encoder','configuration_global_encoder'),keys):
                state_dict[key]=torch.zeros_like(getattr(self,name).weight)
        super()._load_from_state_dict(state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs)

    @property
    def device(self):return self.typed_encoder.device if self.typed_encoder is not None else self.types.weight.device

    def _tensor(self,x,dtype=torch.float32):return torch.as_tensor(np.asarray(x),dtype=dtype).to(self.device,non_blocking=self.device.type=="cuda")

    def type_embeddings(self,rows):
        result=self.types(self._tensor([r['type_index'] for r in rows],torch.long))
        if self.public_stats_encoder is not None:
            stats=self._tensor([public_combat_features(r['type_id'],r.get('level')) for r in rows])
            result=result+self.public_stats_encoder(stats)*(stats.abs().sum(-1)>0)[:,None]
        return result

    def forward(self,obs):
        return self.forward_batch([obs])

    def forward_batch(self,observations,static_draft=None,*,typed_tokens=None):
        if not observations:raise ValueError('Empty observation batch')
        if self.typed_encoder is not None:
            from coc_battle.entity_observation import validate_observation
            for o in observations:
                if o['phase']!='battle':raise ValueError('Typed v1 supports fixed-army combat only')
                size=len(o['entity_arrays']['types']) if 'entity_arrays' in o else len(o['entities'])
                validate_observation(o['typed_entities'],size,len(o['resources']))
        elif any('typed_entities' in o for o in observations):
            raise ValueError('Typed observation requires typed model')
        pooled=None
        unique=[];owners=[];known={}
        if static_draft is None and self.deduplicate_draft and all(o['phase']=='draft' for o in observations):
            # DraftBuilder owns immutable map/entity objects shared by prefixes.
            # Identity avoids merging superficially similar but distinct states.
            for observation in observations:
                entities=observation['entity_arrays'] if 'entity_arrays' in observation else observation['entities']
                key=(id(observation['grid']),id(entities))
                if key not in known:known[key]=len(unique);unique.append(observation)
                owners.append(known[key])
        if unique and len(unique)<len(observations):
            spatial,summary,_=self._encode_entity_batch(unique)
            grid=self._tensor(np.stack([o['grid'] for o in unique]))
            encoded_maps=self.map_encoder(torch.cat((grid,spatial),1))
            indices=self._tensor(owners,torch.long)
            # Indexing retains the graph: every prefix contributes its gradient.
            pooled=self.map_pool(encoded_maps)[indices]
            maps=encoded_maps[indices];summary=summary[indices]
            inventory=self._encode_inventory_batch(observations)
        elif static_draft is None:
            spatial,summary,inventory=self._encode_entity_batch(observations,typed_tokens=typed_tokens)
            grid=self._tensor(np.stack([o['grid'] for o in observations]))
            maps=self.map_encoder(torch.cat((grid,spatial),1))
        else:
            if any(o['phase']!='draft' for o in observations):raise ValueError('Static draft features require draft observations')
            maps,summary=static_draft
            if maps.shape[0]!=len(observations):raise ValueError('Static draft batch mismatch')
            inventory=self._encode_inventory_batch(observations)
        if pooled is None:pooled=self.map_pool(maps)
        if self.typed_encoder is not None:
            context=typed_tokens['context'] if typed_tokens is not None else self.typed_encoder([o['typed_entities']['context'] for o in observations])
        else:
            config=self._tensor([o.get('attack_configuration',{}).get('features',[0.]*CONFIG_GLOBAL_SIZE) for o in observations])
            context=self.global_encoder(self._tensor([o['global'] for o in observations]))+self.configuration_global_encoder(config)
        fused=self.fusion(torch.cat((pooled,summary.flatten(1),inventory,context),1))
        return fused,maps

    def forward_combat_batch(self,observations):
        """One differentiable typed encoding shared by map, context and actions."""
        if self.typed_encoder is None:
            fused,maps=self.forward_batch(observations)
            return fused,maps,None
        groups={key:[n for o in observations for n in o['typed_entities'][key]]
                for key in ('entities','resources','operations')}
        groups['context']=[o['typed_entities']['context'] for o in observations]
        encoded=self.typed_encoder([n for group in groups.values() for n in group])
        tokens={};offset=0
        for key,group in groups.items():
            tokens[key]=encoded[offset:offset+len(group)];offset+=len(group)
        fused,maps=self.forward_batch(observations,typed_tokens=tokens)
        return fused,maps,tokens['operations']

    def _encode_entity_batch(self,observations,*,typed_tokens=None):
        """Encode ragged entities/items once, then scatter and mask by state."""
        height,width=observations[0]['grid'].shape[-2:]
        if any(o['grid'].shape[-2:]!=(height,width) for o in observations):raise ValueError('Batch must use one spatial schema')
        batch=len(observations);packed=any('entity_arrays' in o for o in observations)
        if packed:
            arrays=[o['entity_arrays'] if 'entity_arrays' in o else entity_arrays(o['entities']) for o in observations]
            sizes=[len(a['types']) for a in arrays];rows=None
        else:
            sizes=[len(o['entities']) for o in observations]
            rows=[r for o in observations for r in o['entities']]
        spatial=torch.zeros(batch*height*width,64,device=self.device)
        summary=torch.zeros(batch,8,64,device=self.device)
        if sum(sizes):
            owners=self._tensor([i for i,n in enumerate(sizes) for _ in range(n)],torch.long)
            slots=self._tensor([j for n in sizes for j in range(n)],torch.long)
            if self.typed_encoder is not None:
                tokens=typed_tokens['entities'] if typed_tokens is not None else self.typed_encoder([r for o in observations for r in o['typed_entities']['entities']])
                positions=np.concatenate([a['positions'] for a in arrays]) if packed else np.asarray([r['position'] for r in rows],dtype=np.float32)
            elif packed:
                indices=np.concatenate([a['types'] for a in arrays])
                embeddings=self.types(self._tensor(indices,torch.long))
                if self.public_stats_encoder is not None:
                    ids=np.concatenate([a['ids'] for a in arrays]);levels=np.concatenate([a['levels'] for a in arrays])
                    stats=self._tensor([public_combat_features(int(ident),None if level<0 else int(level)) for ident,level in zip(ids,levels)])
                    embeddings=embeddings+self.public_stats_encoder(stats)*(stats.abs().sum(-1)>0)[:,None]
                features=self._tensor(np.concatenate([a['features'] for a in arrays]))
                positions=np.concatenate([a['positions'] for a in arrays])
            else:
                embeddings=self.type_embeddings(rows);features=self._tensor([r['features'] for r in rows]);positions=np.asarray([r['position'] for r in rows],dtype=np.float32)
            if self.typed_encoder is None:
                tokens=self.entity_encoder(torch.cat((embeddings,features),-1))
                tokens=tokens+self._entity_property_residuals(observations,sizes)
            if self.direction_encoder is not None:
                from training.observation_transport import entity_directions
                directions=np.concatenate([a.get('directions',np.zeros((len(a['types']),3),dtype=np.float32)) for a in arrays]) if packed else entity_directions(rows)
                tokens=tokens+self.direction_encoder(self._tensor(directions))
            padded=torch.zeros(batch,max(sizes),64,device=self.device);padded[owners,slots]=tokens
            mask=torch.ones(batch,max(sizes),dtype=torch.bool,device=self.device);mask[owners,slots]=False
            nonempty=self._tensor([n>0 for n in sizes],torch.bool)
            mask[:,0]=mask[:,0]&nonempty
            if self.entity_relations is not None:
                padded=self.entity_relations(padded,src_key_padding_mask=mask)
                tokens=padded[owners,slots]
            # Coordinates are public CPU inputs, not learned tensors. Compute
            # ragged scatter indices here: CUDA boolean indexing would call
            # nonzero and synchronize the host several times per observation.
            cells=np.floor(positions).astype(np.int64)
            valid=((cells>=0)&(cells<np.array([width,height]))).all(-1)
            owner_indices=np.repeat(np.arange(batch),sizes)
            index=self._tensor(owner_indices[valid]*height*width+cells[valid,1]*width+cells[valid,0],torch.long)
            valid_slots=self._tensor(np.flatnonzero(valid),torch.long)
            spatial=spatial.index_add(0,index,tokens[valid_slots])
            summary,_=self.entity_attention(self.entity_queries[None].expand(batch,-1,-1),padded,padded,
                key_padding_mask=mask,need_weights=False)
            summary=torch.where(nonempty[:,None,None],summary,0.)
            if self.grid_entity_cross is not None:
                raw=self._tensor(np.stack([o['grid'] for o in observations]))
                queries=torch.nn.functional.adaptive_avg_pool2d(self.grid_entity_query(raw),(12,12)).flatten(2).transpose(1,2)+self.grid_entity_positions
                context,_=self.grid_entity_cross(queries,padded,padded,key_padding_mask=mask,need_weights=False)
                context=torch.where(nonempty[:,None,None],context,0.)
                dense=torch.nn.functional.interpolate(context.transpose(1,2).reshape(batch,64,12,12),size=(height,width),mode='bilinear',align_corners=False)
                spatial=spatial+dense.permute(0,2,3,1).reshape(batch*height*width,64)
        inventory=self._encode_inventory_batch(observations,encoded=typed_tokens['resources'] if typed_tokens is not None else None)
        return spatial.view(batch,height,width,64).permute(0,3,1,2),summary,inventory

    def _encode_inventory_batch(self,observations,*,encoded=None):
        if self.typed_encoder is not None:
            if encoded is None:return self.typed_encoder.pool([o['typed_entities']['resources'] for o in observations])
            sizes=[len(o['typed_entities']['resources']) for o in observations]
            owners=self._tensor([i for i,n in enumerate(sizes) for _ in range(n)],torch.long)
            output=encoded.new_zeros(len(observations),64).index_add(0,owners,encoded)
            return output/self._tensor([[max(1,n)**.5] for n in sizes])
        batch=len(observations)
        item_lists=[o['items']+o.get('configuration_attributes',[]) for o in observations]
        items=[r for rows in item_lists for r in rows]
        inventory=torch.zeros(batch,64,device=self.device)
        if items:
            contexts=self._tensor([r.get('context_type_index',0) for r in items],torch.long)
            embeddings=self.type_embeddings(items)+self.types(contexts)*(contexts!=0)[:,None]
            encoded=self.item_encoder(torch.cat((embeddings,self._tensor([r['features'] for r in items])),-1))
            config=self._tensor([r.get('configuration_features',[0.]*CONFIG_ITEM_SIZE) for r in items])
            residual=self.configuration_item_encoder(config)*torch.tanh(encoded)
            attributes=self._tensor([r.get('configuration_attribute',False) for r in items],torch.bool)
            encoded=encoded.masked_fill(attributes[:,None],0.)+residual
            owners=self._tensor([i for i,rows in enumerate(item_lists) for _ in rows],torch.long)
            inventory=inventory.index_add(0,owners,encoded)
        return inventory

    def encode_action_resources(self,observations):
        if self.typed_encoder is not None:
            return self.typed_encoder([r for o in observations for r in o['typed_entities']['operations']])
        resources=[r for o in observations for r in o['resources']]
        return self.item_encoder(torch.cat((self.type_embeddings(resources),self._tensor([r['features'] for r in resources])),-1))

    def _entity_property_residuals(self,observations,sizes):
        """Encode unique property sets once, then bind to exact entity rows."""
        rows=[];groups=[];destinations=[];sources=[];offset=0;group=0
        for obs,size in zip(observations,sizes):
            if size:
                for properties in obs.get('entity_properties',[]):
                    indices=properties['entity_indices']
                    if any(i<0 or i>=size for i in indices):raise ValueError('Entity property index out of bounds')
                    part=properties['rows'];rows.extend(part);groups.extend([group]*len(part))
                    destinations.extend(offset+i for i in indices);sources.extend([group]*len(indices));group+=1
            offset+=size
        output=torch.zeros(sum(sizes),64,device=self.device)
        if not rows:return output
        contexts=self._tensor([r.get('context_type_index',0) for r in rows],torch.long)
        embeddings=self.type_embeddings(rows)+self.types(contexts)*(contexts!=0)[:,None]
        tokens=self.item_encoder(torch.cat((embeddings,self._tensor([r['features'] for r in rows])),-1))
        tokens=torch.tanh(tokens)*self.configuration_item_encoder(self._tensor([r['configuration_features'] for r in rows]))
        pooled=torch.zeros(group,64,device=self.device).index_add(0,self._tensor(groups,torch.long),tokens)
        return output.index_add(0,self._tensor(destinations,torch.long),pooled[self._tensor(sources,torch.long)])

    @torch.no_grad()
    def encode_static_draft(self,observations):
        """Acting-only cache for one frozen-policy draft batch; never used by PPO."""
        if any(o['phase']!='draft' for o in observations):raise ValueError('Static draft features require draft observations')
        spatial,summary,_=self._encode_entity_batch(observations)
        grid=self._tensor(np.stack([o['grid'] for o in observations]))
        return self.map_encoder(torch.cat((grid,spatial),1)),summary

    def _encode_entities(self,obs):
        """Scalar reference used by the numerical-equivalence benchmark."""
        if self.typed_encoder is not None:
            spatial,summary,inventory=self._encode_entity_batch([obs])
            return spatial[0].flatten(1),summary,inventory
        height,width=obs['grid'].shape[-2:]
        rows=obs['entities'];spatial=torch.zeros(64,height*width,device=self.device)
        if rows:
            attrs=self._tensor([r['features'] for r in rows])
            tokens=self.entity_encoder(torch.cat((self.type_embeddings(rows),attrs),-1))
            tokens=tokens+self._entity_property_residuals([obs],[len(rows)])
            if self.direction_encoder is not None:
                from training.observation_transport import entity_directions
                tokens=tokens+self.direction_encoder(self._tensor(entity_directions(rows)))
            positions=self._tensor([r['position'] for r in rows])
            cells=positions.floor().long();valid=((cells>=0)&(cells<self._tensor([width,height],torch.long))).all(-1)
            index=cells[valid,1]*width+cells[valid,0]
            spatial=spatial.index_add(1,index,tokens[valid].T)
            entity_summary,_=self.entity_attention(self.entity_queries[None],tokens[None],tokens[None],need_weights=False)
        else:entity_summary=torch.zeros(1,8,64,device=self.device)
        items=obs['items']+obs.get('configuration_attributes',[])
        if items:
            contexts=self._tensor([r.get('context_type_index',0) for r in items],torch.long)
            embeddings=self.type_embeddings(items)+self.types(contexts)*(contexts!=0)[:,None]
            it=self.item_encoder(torch.cat((embeddings,self._tensor([r['features'] for r in items])),-1))
            residual=self.configuration_item_encoder(self._tensor([r.get('configuration_features',[0.]*CONFIG_ITEM_SIZE) for r in items]))*torch.tanh(it)
            attributes=self._tensor([r.get('configuration_attribute',False) for r in items],torch.bool)
            it=it.masked_fill(attributes[:,None],0.)+residual
            # Sum keeps multiplicity; no padding/truncation or max unit count.
            inventory=it.sum(0,keepdim=True)
        else:inventory=torch.zeros(1,64,device=self.device)
        return spatial,entity_summary,inventory

class SpatialActorCritic(nn.Module):
    """Phase head; a supplied backbone is owned/registered by SharedSpatialPolicy."""
    def __init__(self, *, draft=False, draft_actions=7, backbone=None, recurrent=True,resource_map_attention=False,decision_capacity=0,wait_gate=False,tactical_context=False,tactical_categories=False,native_positions=False,memory_architecture="gru",memory_context=128):
        super().__init__();self.draft=draft;self.hidden_size=256
        if backbone is None:
            self.backbone=SpatialBackbone()
        else:
            object.__setattr__(self,'backbone',backbone)
        self.native_positions=bool(native_positions and not draft)
        self.position_offsets=None
        if self.native_positions:
            from .native_position_head import NativePositionOffsets
            self.position_offsets=NativePositionOffsets(self.backbone.map_channels)
        self.recurrent=recurrent
        self.memory=nn.GRUCell(256,256) if recurrent else nn.Identity()
        if memory_architecture not in ('gru','causal-transformer'):raise ValueError('Unknown memory architecture')
        self.memory_architecture=memory_architecture
        if memory_architecture=='causal-transformer':
            if not recurrent:raise ValueError('Transformer memory requires recurrent=True')
            from .causal_memory import CausalTransformerMemory
            # Keep all common freshly initialized weights identical to the GRU arm.
            with torch.random.fork_rng(devices=[]):
                self.memory=CausalTransformerMemory(context=memory_context)
        self.value=nn.Linear(256,1)
        self.draft_policy=nn.Linear(256,draft_actions) if draft else None
        self.wait_gate=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1)) if wait_gate and not draft else None
        self.tactical_categories=tactical_categories
        if tactical_context and not draft:
            from .tactical_context import SIZE as CONTEXT_SIZE
            self.tactical_head=nn.Sequential(nn.Linear(CONTEXT_SIZE,128),nn.SiLU(),nn.Linear(128,16 if tactical_categories else 1))
            nn.init.zeros_(self.tactical_head[-1].weight);nn.init.zeros_(self.tactical_head[-1].bias)
        else:self.tactical_head=None
        if self.wait_gate is not None:
            nn.init.zeros_(self.wait_gate[-1].weight);nn.init.zeros_(self.wait_gate[-1].bias)
        if not draft:
            self.kind_embedding=nn.Embedding(len(KINDS),16)
            self.resource_encoder=nn.Sequential(nn.Linear(64+16,128),nn.SiLU())
            self.resource_head=nn.Sequential(nn.Linear(256+128,128),nn.SiLU(),nn.Linear(128,1))
            # This scalar shifts every candidate equally and is unidentifiable
            # under softmax. Keep its checkpoint slot/value, but do not let
            # Adam amplify roundoff-only gradients when batches are chunked.
            self.resource_head[-1].bias.requires_grad_(False)
            self.cell_query=nn.Linear(256+128,self.backbone.map_channels)
            self.cell_bias=nn.Conv2d(self.backbone.map_channels,1,1)
            self.count_head=nn.Linear(256+128, len(COUNTS))
            self.resource_map_attention=nn.MultiheadAttention(128,4,kdim=self.backbone.map_channels,vdim=self.backbone.map_channels,batch_first=True) if resource_map_attention else None
            self.decision_adapter=None
            if decision_capacity:
                from .decision_capacity import DecisionCapacity,ResourceCapacityHead,CountCapacityHead
                self.decision_adapter=DecisionCapacity(decision_capacity)
                self.resource_head=ResourceCapacityHead(self.resource_head,self.decision_adapter)
                self.count_head=CountCapacityHead(self.count_head,self.decision_adapter)


    @property
    def device(self):return self.backbone.device
    @property
    def types(self):return self.backbone.types
    @property
    def item_encoder(self):return self.backbone.item_encoder
    def _tensor(self,x,dtype=torch.float32):return torch.as_tensor(np.asarray(x),dtype=dtype).to(self.device,non_blocking=self.device.type=="cuda")
    def initial_memory(self,batch):
        if self.memory_architecture=='causal-transformer':return self.memory.initial_state(batch,self.device)
        return torch.zeros(batch,self.hidden_size,device=self.device)

    def memory_step(self,fused,state=None):
        if self.memory_architecture=='causal-transformer':return self.memory.step(fused,state)
        current=self.memory(fused,state) if self.recurrent else self.memory(fused)
        return current,current

    def encode(self,obs,hidden=None,encoded=None):
        fused,maps=self.backbone(obs) if encoded is None else encoded
        current,state=self.memory_step(fused,hidden)
        return current,maps,self.value(current)[0,0]

    def _resource_context(self,encoded,maps,sizes,owners=None,slots=None):
        """Each candidate queries spatial features before resource selection."""
        if self.resource_map_attention is None:return encoded
        if owners is None:
            owners=self._tensor([i for i,n in enumerate(sizes) for _ in range(n)],torch.long)
            slots=self._tensor([j for n in sizes for j in range(n)],torch.long)
        queries=encoded.new_zeros(len(sizes),max(sizes),128);queries[owners,slots]=encoded
        map_tokens=torch.nn.functional.adaptive_avg_pool2d(maps,(12,12)).flatten(2).transpose(1,2)
        context,_=self.resource_map_attention(queries,map_tokens,map_tokens,need_weights=False)
        return encoded+context[owners,slots]

    def adjust_resource_logits(self,logits,hidden,observations):
        """Zero-initialized state-only WAIT residual, shared by acting/replay."""
        if self.wait_gate is not None:
            mask=np.zeros(tuple(logits.shape),dtype=bool)
            for i,o in enumerate(observations):
                mask[i,:len(o['resources'])]=[r['kind']=='wait' for r in o['resources']]
            logits=logits+self.wait_gate(hidden)*self._tensor(mask,torch.bool)
        if self.tactical_head is not None:
            from .tactical_context import resource_context
            features=[o['tactical_context_features'] if 'tactical_context_features' in o else resource_context(o) for o in observations]
            delta=self.tactical_head(self._tensor(np.concatenate(features)))
            if self.tactical_categories:
                from .tactical_context import resource_category
                categories=self._tensor([resource_category(r) for o in observations for r in o['resources']],torch.long)
                delta=delta.gather(1,categories[:,None])[:,0]
            else:delta=delta.squeeze(-1)
            owners=self._tensor([i for i,a in enumerate(features) for _ in a],torch.long)
            slots=self._tensor([j for a in features for j in range(len(a))],torch.long)
            adjustment=torch.zeros_like(logits);adjustment[owners,slots]=delta
            logits=logits+adjustment
        return logits

    def distributions(self,obs,hidden=None,encoded=None):
        fused,maps=self.backbone(obs) if encoded is None else encoded
        hidden,state=self.memory_step(fused,hidden)
        value=self.value(hidden)[0,0]
        if self.draft:return Categorical(logits=self.draft_policy(hidden)[0]),value,state,None
        resources=obs['resources']
        if not resources:raise ValueError('No actions after battle termination')
        item=self.backbone.encode_action_resources([obs])
        kinds=self._tensor([KINDS.index(r['kind']) for r in resources],torch.long)
        encoded=self.resource_encoder(torch.cat((item,self.kind_embedding(kinds)),-1))
        encoded=self._resource_context(encoded,maps,[len(resources)])
        joint=torch.cat((hidden.expand(len(resources),-1),encoded),-1)
        logits=self.resource_head(joint).squeeze(-1)+self._tensor([r.get('logit_bias',0.) for r in resources])
        resource=Categorical(logits=self.adjust_resource_logits(logits[None],hidden,[obs])[0])
        return resource,value,state,(maps,joint)

    def conditional(self,obs,resource,aux):
        maps,joint=aux;r=obs['resources'][resource];j=joint[resource]
        count=Categorical(logits=self.count_head(j).masked_fill(~self._tensor(r['count_mask'],torch.bool),-1e9))
        cell=None
        if r['spatial']:
            logits=(maps[0]*self.cell_query(j)[:,None,None]).sum(0)/math.sqrt(self.backbone.map_channels)+self.cell_bias(maps)[0,0]
            logits=resize_position_logits(logits,r['position_mask'].shape)
            cell=Categorical(logits=logits.flatten().masked_fill(~self._tensor(r['position_mask'],torch.bool).flatten(),-1e9))
        return cell,count

    @torch.no_grad()
    def act(self,obs,hidden=None,*,greedy=False):
        if self.native_positions:return self.act_batch([obs],[hidden],greedy=greedy)[0]
        dist,value,hidden,aux=self.distributions(obs,hidden)
        pick=lambda d:d.logits.argmax() if greedy else d.sample()
        chosen=pick(dist);logp=dist.log_prob(chosen)
        if self.draft:return int(chosen),float(logp),float(value),hidden
        ri=int(chosen);cell,count=self.conditional(obs,ri,aux)
        ci=pick(count);logp=logp+count.log_prob(ci)
        action={'resource':ri,'count_index':int(ci)}
        if cell is not None:
            xy=pick(cell);action['cell']=int(xy);logp=logp+cell.log_prob(xy)
        return action,float(logp),float(value),hidden

    @torch.no_grad()
    def act_batch(self,observations,hiddens=None,*,greedy=False,static_draft=None,generators=None):
        """One GPU pass for independent environments, with exact per-state masks."""
        # Native masks guarantee valid categories. Distribution argument validation
        # otherwise synchronizes CUDA repeatedly; PPO replay retains validation.
        if not observations: return []
        if not self.draft and any(bool(o.get("native_positions",False))!=self.native_positions for o in observations):raise ValueError("Model/observation native position mode mismatch")
        batch=len(observations);action_items=None
        if not self.draft and self.backbone.typed_encoder is not None:
            fused,maps,action_items=self.backbone.forward_combat_batch(observations)
        else:fused,maps=self.backbone.forward_batch(observations,static_draft=static_draft)
        if self.recurrent:
            hiddens=hiddens or [None]*batch
            previous=torch.cat([h if h is not None else self.initial_memory(1) for h in hiddens])
            hidden,state=self.memory_step(fused,previous)
        else:hidden,state=self.memory_step(fused)
        values=self.value(hidden).squeeze(-1)
        def pick(dist,lengths=None,enabled=None):
            if greedy:return dist.logits.argmax(-1)
            if generators is None:return dist.sample()
            # Match scalar Categorical.sample, including each state's original
            # resource width and skipping cell RNG for nonspatial actions.
            result=[]
            for i,generator in enumerate(generators):
                if enabled is not None and not enabled[i]:
                    result.append(torch.zeros((),dtype=torch.long,device=self.device));continue
                probs=dist.probs[i,:lengths[i]] if lengths is not None else dist.probs[i]
                result.append(torch.multinomial(probs,1,replacement=True,generator=generator)[0])
            return torch.stack(result)
        if self.draft:
            dist=Categorical(logits=self.draft_policy(hidden),validate_args=False);choices=pick(dist)
            rows=torch.stack((choices,dist.log_prob(choices),values),-1).cpu().tolist()
            if not all(math.isfinite(v) for row in rows for v in row):raise FloatingPointError('Non-finite policy output')
            return [(int(a),lp,v,state[i:i+1]) for i,(a,lp,v) in enumerate(rows)]
        sizes=[len(o['resources']) for o in observations]
        if not all(sizes):raise ValueError('No actions after battle termination')
        resources=[r for o in observations for r in o['resources']]
        item=action_items if action_items is not None else self.backbone.encode_action_resources(observations)
        kinds=self._tensor([KINDS.index(r['kind']) for r in resources],torch.long)
        encoded=self.resource_encoder(torch.cat((item,self.kind_embedding(kinds)),-1))
        owners=self._tensor([i for i,n in enumerate(sizes) for _ in range(n)],torch.long)
        slots=self._tensor([j for n in sizes for j in range(n)],torch.long)
        encoded=self._resource_context(encoded,maps,sizes,owners,slots)
        joint=torch.cat((hidden[owners],encoded),-1)
        logits=torch.full((batch,max(sizes)),-1e9,device=self.device)
        logits[owners,slots]=self.resource_head(joint).squeeze(-1)+self._tensor([r.get('logit_bias',0.) for r in resources])
        resource=Categorical(logits=self.adjust_resource_logits(logits,hidden,observations),validate_args=False);choices=pick(resource,lengths=sizes)
        # Copy only resource choices to retrieve their variable native masks.
        chosen=choices.cpu().tolist();selected=[o['resources'][i] for o,i in zip(observations,chosen)]
        offsets=np.cumsum([0]+sizes[:-1]).tolist()
        indices=self._tensor([offset+i for offset,i in zip(offsets,chosen)],torch.long)
        selected_joint=joint[indices]
        count=Categorical(logits=self.count_head(selected_joint).masked_fill(
            ~self._tensor([r['count_mask'] for r in selected],torch.bool),-1e9),validate_args=False)
        counts=pick(count);lp=resource.log_prob(choices)+count.log_prob(counts)
        spatial=self._tensor([r['spatial'] for r in selected],torch.bool)
        masks=np.stack([np.asarray(r['position_mask']).reshape(-1) if r['spatial'] else np.ones(math.prod(position_shape(observations[0])),dtype=bool) for r in selected])
        cell_logits=(maps*self.cell_query(selected_joint)[:,:,None,None]).sum(1)/math.sqrt(self.backbone.map_channels)+self.cell_bias(maps)[:,0]
        cell_logits=resize_position_logits(cell_logits,position_shape(observations[0]))
        cell=Categorical(logits=cell_logits.flatten(1).masked_fill(~self._tensor(masks,torch.bool),-1e9),validate_args=False)
        cells=pick(cell,enabled=[r['spatial'] for r in selected]);lp=lp+torch.where(spatial,cell.log_prob(cells),0.)
        offset_rows=None
        if self.native_positions:
            context=self.position_offsets.context(selected_joint,maps,cells,position_shape(observations[0]))
            x=self.position_offsets.x(context);dx=pick(x,enabled=[r['spatial'] for r in selected])
            y=self.position_offsets.y(context,dx);dy=pick(y,enabled=[r['spatial'] for r in selected])
            lp=lp+torch.where(spatial,x.log_prob(dx)+y.log_prob(dy),0.)
            offset_rows=torch.stack((dx,dy),-1).cpu().tolist()
        rows=torch.stack((counts,cells,lp,values),-1).cpu().tolist()
        if not all(math.isfinite(v) for row in rows for v in row):raise FloatingPointError('Non-finite policy output')
        results=[]
        for i,(ci,xy,logp,value) in enumerate(rows):
            action=dict(resource=chosen[i],count_index=int(ci))
            if selected[i]['spatial']:
                action['cell']=int(xy)
                if offset_rows is not None:action.update(offset_x=int(offset_rows[i][0]),offset_y=int(offset_rows[i][1]))
            results.append((action,logp,value,state[i:i+1]))
        return results

    def evaluate_batch(self,observations,actions):
        """Vectorized PPO replay for memory-free states, without padded actions."""
        if self.recurrent:raise ValueError('Recurrent training requires ordered replay')
        if not observations or len(observations)!=len(actions):raise ValueError('Invalid replay batch')
        hidden,maps=self.backbone.forward_batch(observations)
        return self.evaluate_encoded_batch(observations,actions,hidden,maps)

    def evaluate_encoded_batch(self,observations,actions,hidden,maps,*,skip_nonspatial=False,action_items=None):
        """Evaluate action heads after an externally ordered recurrent update."""
        values=self.value(hidden).squeeze(-1)
        if self.draft:
            dist=Categorical(logits=self.draft_policy(hidden))
            return dist.log_prob(self._tensor(actions,torch.long)),values,dist.entropy()
        sizes=[len(o['resources']) for o in observations]
        if not all(sizes):raise ValueError('No actions after battle termination')
        resources=[r for o in observations for r in o['resources']]
        items=action_items if action_items is not None else self.backbone.encode_action_resources(observations)
        kinds=self._tensor([KINDS.index(r['kind']) for r in resources],torch.long)
        encoded=self.resource_encoder(torch.cat((items,self.kind_embedding(kinds)),-1))
        owners=self._tensor([i for i,n in enumerate(sizes) for _ in range(n)],torch.long)
        slots=self._tensor([j for n in sizes for j in range(n)],torch.long)
        encoded=self._resource_context(encoded,maps,sizes,owners,slots)
        joint=torch.cat((hidden[owners],encoded),-1)
        logits=torch.full((len(observations),max(sizes)),-1e9,device=self.device)
        logits[owners,slots]=self.resource_head(joint).squeeze(-1)+self._tensor([r.get('logit_bias',0.) for r in resources])
        resource=Categorical(logits=self.adjust_resource_logits(logits,hidden,observations))
        chosen=[a['resource'] for a in actions];selected=[o['resources'][i] for o,i in zip(observations,chosen)]
        offsets=np.cumsum([0]+sizes[:-1]).tolist()
        indices=self._tensor([offset+i for offset,i in zip(offsets,chosen)],torch.long)
        selected_joint=joint[indices]
        counts=self._tensor([a['count_index'] for a in actions],torch.long)
        count=Categorical(logits=self.count_head(selected_joint).masked_fill(
            ~self._tensor([r['count_mask'] for r in selected],torch.bool),-1e9))
        logp=resource.log_prob(self._tensor(chosen,torch.long))+count.log_prob(counts)
        entropy=resource.entropy()+count.entropy()
        if skip_nonspatial and not any(r['spatial'] for r in selected):return logp,values,entropy
        masks=np.stack([np.asarray(r['position_mask']).reshape(-1) if r['spatial'] else np.ones(math.prod(position_shape(observations[0])),dtype=bool) for r in selected])
        cell_logits=(maps*self.cell_query(selected_joint)[:,:,None,None]).sum(1)/math.sqrt(self.backbone.map_channels)+self.cell_bias(maps)[:,0]
        cell_logits=resize_position_logits(cell_logits,position_shape(observations[0]))
        cell=Categorical(logits=cell_logits.flatten(1).masked_fill(~self._tensor(masks,torch.bool),-1e9))
        cells=self._tensor([a.get('cell',0) for a in actions],torch.long)
        spatial=self._tensor([r['spatial'] for r in selected],torch.bool)
        if self.native_positions:
            fine_logp,fine_entropy=self.position_offsets.replay(selected_joint,maps,cells,position_shape(observations[0]),actions,spatial)
            logp=logp+fine_logp;entropy=entropy+fine_entropy
        return logp+torch.where(spatial,cell.log_prob(cells),0.),values,entropy+torch.where(spatial,cell.entropy(),0.)

    def evaluate(self,obs,action,hidden=None,encoded=None):
        resource,value,hidden,aux=self.distributions(obs,hidden,encoded)
        if self.draft:
            return resource.log_prob(torch.tensor(action,device=self.device)),value,resource.entropy(),hidden
        ri=action['resource'];cell,count=self.conditional(obs,ri,aux)
        logp=resource.log_prob(torch.tensor(ri,device=self.device))+count.log_prob(torch.tensor(action['count_index'],device=self.device))
        entropy=resource.entropy()+count.entropy()
        if cell is not None:
            logp=logp+cell.log_prob(torch.tensor(action['cell'],device=self.device));entropy=entropy+cell.entropy()
            if self.native_positions:
                fine_logp,fine_entropy=self.position_offsets.replay(aux[1][ri:ri+1],aux[0],self._tensor([action['cell']],torch.long),position_shape(obs),[action],self._tensor([True],torch.bool))
                logp=logp+fine_logp[0];entropy=entropy+fine_entropy[0]
        return logp,value,entropy,hidden


class SharedSpatialPolicy(nn.Module):
    """Shared spatial/semantic encoder with separate draft/combat GRUs and heads."""
    def __init__(self, *, recurrent=True,map_channels=64,residual_blocks=2,architecture="baseline",public_combat_stats=False,resource_map_attention=False,decision_capacity=0,wait_gate=False,tactical_context=False,tactical_categories=False,public_directions=False,native_positions=False,input_encoding="legacy",memory_architecture="gru",memory_context=128):
        super().__init__()
        self.backbone=SpatialBackbone(map_channels=map_channels,residual_blocks=residual_blocks,architecture=architecture,public_combat_stats=public_combat_stats,public_directions=public_directions,input_encoding=input_encoding)
        self.draft=SpatialActorCritic(backbone=self.backbone,recurrent=recurrent,resource_map_attention=resource_map_attention,decision_capacity=decision_capacity)
        self.combat=SpatialActorCritic(backbone=self.backbone,recurrent=recurrent,resource_map_attention=resource_map_attention,decision_capacity=decision_capacity,wait_gate=wait_gate,tactical_context=tactical_context,tactical_categories=tactical_categories,native_positions=native_positions,memory_architecture=memory_architecture,memory_context=memory_context)

    @property
    def device(self):return self.backbone.device

    def parameter_counts(self):
        return dict(shared=sum(p.numel() for p in self.backbone.parameters()),
                    draft_head=sum(p.numel() for p in self.draft.parameters()),
                    combat_head=sum(p.numel() for p in self.combat.parameters()),
                    total=sum(p.numel() for p in self.parameters()))
