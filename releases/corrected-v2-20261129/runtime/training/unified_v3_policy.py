"""Opt-in network-v3 actor. Official-actions-v3 engine protocol is unchanged.

Old checkpoints stay on UnifiedAttackPolicy. This actor's manifest records the
new network AND tile50/offset512 action encoding; no silent checkpoint migration.
"""
from dataclasses import dataclass
import hashlib
import json
import pickle
import numpy as np
import torch
from torch import nn
from coc_battle.unified_actions import PROTOCOL,FIELDS,candidates,matching,resolve,manifest
from coc_battle.entity_schema import registry_manifest
from coc_battle.v3_positions import ENCODING,tile_mask,offset_masks
from .unified_policy import UnifiedAttackPolicy,UnifiedPolicyConfig,mlp
from .v3_backbone import V3Backbone
from .v3_set_encoder import typed_json


@dataclass(frozen=True)
class UnifiedV3Config(UnifiedPolicyConfig):
    encoder_layers:int=2
    decoder_layers:int=2
    recursive_encoder:str='transformer'
    spatial_grid_size:int=50
    attribute_encoding:str='json'
    spatial_pooling:str='mean'
    frontend_sharing:str='independent'
    pre_fusion_interaction:bool=True
    spatial_branch:bool=True
    frontend_mode:str='generic'
    fusion_scene_token:bool=False
    candidate_identity_residual:bool=False
    attribute_record_mlp:bool=False
    v2_scene_fusion:bool=False
    adaptive_candidate_fusion:bool=False
    owner_detail_gate:bool=False
    relation_object_pooling:bool=False
    status_separated_pooling:bool=False
    joint_object_fusion:bool=False
    owner_field_pooling:bool=False
    v2_control_details:bool=False


class V3PositionHead(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.query=mlp(d,d);self.key=mlp(d,d);self.bias=nn.Linear(d,1)
        self.bias.bias.requires_grad_(False)
        self.offset_context=mlp(2*d,d)
        self.offset_x=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,512))
        self.x_embedding=nn.Embedding(512,d)
        self.offset_y=nn.Sequential(nn.Linear(2*d,2*d),nn.GELU(),nn.Linear(2*d,512))


class UnifiedV3Policy(UnifiedAttackPolicy):
    def __init__(self,config=None):
        config=config or UnifiedV3Config()
        if config.recursive_encoder not in ('transformer','gated'):raise ValueError('Unknown recursive encoder')
        if config.width!=128:raise ValueError('Network-v3 initial contract is D=128')
        if config.spatial_grid_size not in (10,50):raise ValueError('Spatial fusion grid must be 10 or 50')
        if config.attribute_encoding not in ('json','typed'):raise ValueError('Unknown attribute encoding')
        if config.attribute_encoding=='typed' and config.recursive_encoder!='gated':raise ValueError('Typed attributes require gated recursion')
        if config.spatial_pooling not in ('mean','weighted'):raise ValueError('Unknown spatial pooling')
        if config.spatial_pooling=='weighted' and config.spatial_grid_size!=10:raise ValueError('Weighted pooling requires 10x10 fusion regions')
        if config.frontend_sharing not in ('independent','shared'):raise ValueError('Unknown frontend sharing')
        if config.frontend_sharing=='shared' and config.recursive_encoder!='gated':raise ValueError('Shared frontends require gated recursion')
        if type(config.pre_fusion_interaction) is not bool:raise ValueError('Boolean pre-fusion interaction flag required')
        if type(config.spatial_branch) is not bool:raise ValueError('Boolean spatial branch flag required')
        if not config.spatial_branch and config.pre_fusion_interaction:raise ValueError('Entity-only fusion has no pre-fusion branch interaction')
        if type(config.fusion_scene_token) is not bool:raise ValueError('Boolean fusion scene token required')
        if type(config.candidate_identity_residual) is not bool:raise ValueError('Boolean candidate identity residual required')
        if config.candidate_identity_residual and config.frontend_mode!='object_core':raise ValueError('Candidate identity residual requires unified object encoding')
        if type(config.adaptive_candidate_fusion) is not bool:raise ValueError('Boolean adaptive candidate fusion flag required')
        if config.adaptive_candidate_fusion and not config.candidate_identity_residual:raise ValueError('Adaptive candidate fusion requires the complete object identity residual')
        if type(config.attribute_record_mlp) is not bool:raise ValueError('Boolean attribute record MLP required')
        if type(config.owner_detail_gate) is not bool:raise ValueError('Boolean owner detail gate required')
        if type(config.relation_object_pooling) is not bool:raise ValueError('Boolean relation object pooling required')
        if type(config.status_separated_pooling) is not bool:raise ValueError('Boolean status separated pooling required')
        if type(config.joint_object_fusion) is not bool:raise ValueError('Boolean joint object fusion required')
        if type(config.owner_field_pooling) is not bool:raise ValueError('Boolean owner field pooling required')
        if config.owner_field_pooling and (config.frontend_mode!='object_core' or config.attribute_record_mlp or config.owner_detail_gate or config.relation_object_pooling or config.status_separated_pooling or config.joint_object_fusion):raise ValueError('Owner field pooling requires the unchanged shared object-core encoder')
        if config.joint_object_fusion and (config.frontend_mode!='object_core' or config.attribute_record_mlp or config.owner_detail_gate or config.relation_object_pooling or config.status_separated_pooling):raise ValueError('Joint object fusion requires the unchanged shared object-core encoder')
        if config.status_separated_pooling and (config.frontend_mode!='object_core' or config.attribute_record_mlp or config.owner_detail_gate or config.relation_object_pooling):raise ValueError('Status separated pooling requires the unchanged shared object-core encoder')
        if config.relation_object_pooling and config.frontend_mode!='object_core':raise ValueError('Relation object pooling requires unified object encoding')
        if config.owner_detail_gate and config.frontend_mode!='object_core':raise ValueError('Owner detail gate requires unified object encoding')
        if config.attribute_record_mlp and config.frontend_mode!='object_core':raise ValueError('Attribute record MLP requires unified object encoding')
        if type(config.v2_scene_fusion) is not bool:raise ValueError('Boolean V2 scene fusion flag required')
        if config.v2_scene_fusion and (config.frontend_mode!='object_core' or config.spatial_branch or config.pre_fusion_interaction or not config.fusion_scene_token or config.encoder_layers!=3):raise ValueError('V2 scene fusion requires three-layer unified objects and independent scene token without spatial/pre-fusion branches')
        if config.fusion_scene_token and (config.frontend_mode not in ('hybrid','hybrid_compact','object_core','v2') or config.spatial_branch):raise ValueError('Independent control token requires a hybrid entity-only frontend')
        if config.frontend_mode not in ('generic','hybrid','hybrid_compact','object_core','v2'):raise ValueError('Unknown frontend mode')
        if config.frontend_mode in ('hybrid','hybrid_compact','object_core','v2') and config.frontend_sharing!='shared':raise ValueError('Hybrid frontend requires shared encoding')
        if type(config.v2_control_details) is not bool:raise ValueError('Boolean V2 control detail flag required')
        if config.v2_control_details and config.frontend_mode!='v2':raise ValueError('V2 control details require restored V2 encoding')
        if config.frontend_mode=='v2' and (config.spatial_branch or config.pre_fusion_interaction or config.encoder_layers!=3 or not config.fusion_scene_token):raise ValueError('V2 encoding requires original three-layer scene fusion without spatial/pre-fusion branches')
        super().__init__(config)
        if config.frontend_mode=='v2':
            from .v2_encoding_backbone import V2EncodingBackbone
            self.backbone=V2EncodingBackbone(self.backbone,control_details=config.v2_control_details)
        else:self.backbone=V3Backbone(config)
        d=config.width
        self.position_head=V3PositionHead(d)
        if not config.spatial_branch:
            self.position_head.coordinates=mlp(2,d)
            self.position_head.local_attention=nn.MultiheadAttention(d,config.attention_heads,batch_first=True)
            self.position_head.local_norm=nn.LayerNorm(d)

    def token_embeddings(self,tokens):
        if not tokens:return self.query.new_empty((0,self.config.width))
        encoded=self.backbone.typed_encoder([t['node'] for t in tokens]) if self.config.frontend_mode=='v2' else self.backbone.resource_encoder.encode_typed([t['node'] for t in tokens])
        fields=torch.tensor([FIELDS.index(t['field']) for t in tokens],device=self.device)
        extra=torch.zeros_like(encoded)
        from coc_battle.unified_actions import OPERATIONS
        for field,embedding,lookup in (
            ('operation',self.operations,{v:i for i,v in enumerate(OPERATIONS)}),
            ('source',self.sources,{'army':0,'donated':1}),('mode',self.modes,{0:0,1:1})):
            ix=[i for i,t in enumerate(tokens) if t['field']==field]
            if ix:
                ids=torch.tensor(ix,device=self.device)
                values=torch.tensor([lookup[tokens[i]['value']] for i in ix],device=self.device)
                extra=extra.index_copy(0,ids,embedding(values))
        return self.prefix_norm(encoded+self.fields(fields)+extra)

    def begin_training_inputs(self):
        self.backbone.begin_training_inputs()
        self._input_tensors={};self._input_bytes=0;self._input_hits=0
        self._input_metadata={};self._metadata_bytes=0;self._metadata_hits=0
    def end_training_inputs(self):
        stats=self.backbone.end_training_inputs()
        stats.update(actor_tensor_bytes=self._input_bytes,actor_cache_hits=self._input_hits)
        stats.update(actor_metadata_bytes=self._metadata_bytes,actor_metadata_hits=self._metadata_hits)
        self._input_tensors=None;self._input_bytes=0
        self._input_metadata=None;self._metadata_bytes=0
        return stats

    def input_metadata(self,key,build):
        """Cache immutable CPU mask/index data, never learned activations."""
        cache=getattr(self,'_input_metadata',None)
        if cache is not None and key in cache:
            self._metadata_hits+=1
            return cache[key]
        value=build()
        if cache is not None:
            size=len(pickle.dumps(value,protocol=5))
            if self._metadata_bytes+size<=32*1024**2:
                cache[key]=value;self._metadata_bytes+=size
        return value

    def memory_batch(self,observations):
        for o in observations:
            if o.get('protocol')!=PROTOCOL or o['phase'] not in ('draft','battle'):raise ValueError('Invalid unified observation')
            if o['typed_entities']['registry_hash']!=registry_manifest()['sha256']:raise ValueError('Entity registry mismatch')
        return self.backbone.forward_batch(observations)

    def position_features(self,memory,cellids,batch_indices=None):
        ids=cellids
        if self.config.spatial_grid_size==10:
            ids=(cellids//50//5)*10+(cellids%50//5)
        features=memory[0,ids] if batch_indices is None else memory[batch_indices[:,None],ids]
        if self.config.spatial_grid_size==10:
            from .v3_set_encoder import sinusoidal
            position=torch.cat((sinusoidal((cellids%50).to(features.dtype),self.config.width//2),
                                sinusoidal((cellids//50).to(features.dtype),self.config.width//2)),-1)
            features=features+position
        return features

    def _single(self,obs,action=None,*,greedy=False,generator=None):
        if obs.get('protocol')!=PROTOCOL or obs['phase'] not in ('draft','battle'):raise ValueError('Invalid unified observation')
        if obs['typed_entities']['registry_hash']!=registry_manifest()['sha256']:raise ValueError('Entity registry mismatch')
        if action is not None:
            if action.get('position_encoding')!=ENCODING:raise ValueError('Network-v3 requires explicit tile50 action encoding')
            resolve(obs,action)
        memory=self.backbone(obs);prefix=[];chosen=[];lp=memory.sum()*0;entropy=lp
        while True:
            opts=candidates(obs,chosen)
            if not opts:break
            selected=None
            if action is not None:
                if len(chosen)>=len(action['choices']):raise ValueError('Incomplete replay choice')
                saved=action['choices'][len(chosen)]
                selected=next((i for i,t in enumerate(opts) if (t['field'],t['value'])==(saved['field'],saved['value'])),None)
                if selected is None:raise ValueError('Masked replay choice')
            enc=self.token_embeddings(opts);ctx=self.context(memory,prefix,FIELDS.index(opts[0]['field']))
            ix,p,e=self.pick(self.choice_head(ctx,enc),selected,greedy=greedy,generator=generator)
            lp=lp+p;entropy=entropy+e;chosen.append(opts[ix]);prefix.append(enc[ix])
        matches=matching(obs,chosen)
        if len(matches)!=1:raise ValueError('Ambiguous action')
        spec=matches[0];active=spec['field_active'];op=chosen[0]['value']
        qctx=self.context(memory,prefix,len(FIELDS));maximum=spec['maximum'] if active['quantity'] else 1
        n=1
        if active['quantity']:
            ix,p,e=self.pick(self.quantity_head(qctx,maximum,op=='wait'),None if action is None else action['quantity']-1,greedy=greedy,generator=generator)
            n=ix+1;lp=lp+p;entropy=entropy+e
        prefix.append(self.quantity_head.embeddings(memory.new_tensor([n]),maximum,op=='wait')[0])
        position=dict(cell=0,offset_x=0,offset_y=0)
        if active['position']:
            ctx=self.context(memory,prefix,len(FIELDS)+1)
            mask=spec['position_mask'];cells=np.flatnonzero(tile_mask(mask))
            # Coarse cells use the corresponding fused spatial tokens directly.
            ids=torch.as_tensor(cells,device=self.device);local=self.position_features(memory,ids)
            logits=(self.position_head.key(local)*self.position_head.query(ctx)).sum(-1)/(self.config.width**.5)+self.position_head.bias(local).squeeze(-1)
            selected=None
            if action is not None:
                found=np.flatnonzero(cells==action['position']['cell'])
                if len(found)!=1:raise ValueError('Masked replay tile')
                selected=int(found[0])
            ix,p,e=self.pick(logits,selected,greedy=greedy,generator=generator);lp=lp+p;entropy=entropy+e;cell=int(cells[ix])
            ctx=self.position_head.offset_context(torch.cat((ctx,local[ix]),-1))
            xm=torch.as_tensor(offset_masks(mask,cell),device=self.device)
            # Base pick validates finite logits; select only allowed candidates.
            xids=torch.nonzero(xm).flatten();xlogits=self.position_head.offset_x(ctx)[xids]
            selected=None if action is None else int(torch.nonzero(xids==action['position']['offset_x']).flatten()[0])
            j,p,e=self.pick(xlogits,selected,greedy=greedy,generator=generator);lp=lp+p;entropy=entropy+e;dx=int(xids[j])
            ym=torch.as_tensor(offset_masks(mask,cell,dx),device=self.device);yids=torch.nonzero(ym).flatten()
            ylogits=self.position_head.offset_y(torch.cat((ctx,self.position_head.x_embedding.weight[dx]),-1))[yids]
            selected=None if action is None else int(torch.nonzero(yids==action['position']['offset_y']).flatten()[0])
            j,p,e=self.pick(ylogits,selected,greedy=greedy,generator=generator);lp=lp+p;entropy=entropy+e
            position=dict(cell=cell,offset_x=dx,offset_y=int(yids[j]))
        result=dict(protocol=PROTOCOL,position_encoding=ENCODING,choices=[dict(field=t['field'],value=t['value']) for t in chosen],
                    quantity=n,position=position,field_active=dict(active))
        resolve(obs,result)
        return result,lp,entropy,chosen

    def _batch(self,observations,actions=None,*,greedy=False,generators=None):
        from .v3_batched_actor import batch_actor
        if not observations or (actions is not None and len(actions)!=len(observations)):raise ValueError('Empty/misaligned batch')
        if generators is not None and len(generators)!=len(observations):raise ValueError('One generator per episode required')
        # Dynamic microbatches retain real vectorized execution while bounding
        # 2500-token fusion graphs. Learner replay window is independent.
        chunks=[];lps=[];ents=[]
        for start,stop in self.batch_slices(observations,training=actions is not None):
            result,lp,ent=batch_actor(self,observations[start:stop],None if actions is None else actions[start:stop],greedy=greedy,generators=None if generators is None else generators[start:stop])
            if result is not None:chunks.extend(result)
            lps.append(lp);ents.append(ent)
        return None if actions is not None else chunks,torch.cat(lps),torch.cat(ents)

    def batch_slices(self,observations,*,training=False):
        light=self.config.recursive_encoder=='gated'
        limit=getattr(self,'replay_batch_limit',32 if light else 16) if training else getattr(self,'batch_limit',32 if light else 8)
        budget=getattr(self,'replay_token_budget',128000 if light else 50000) if training else getattr(self,'attention_token_budget',128000 if light else 16384)
        if type(limit) is not int or limit<1 or type(budget) is not int or budget<1:raise ValueError('Positive microbatch/token budgets required')
        start=0
        while start<len(observations):
            stop=start;total=0
            while stop<len(observations) and stop-start<limit:
                p=observations[stop]['typed_entities'];size=(self.config.spatial_grid_size**2 if self.config.spatial_branch else 0)+1+int(self.config.fusion_scene_token)+len(p['entities'])+len(p['resources'])
                if stop>start and total+size>budget:break
                total+=size;stop+=1
            yield start,stop
            start=stop

    def checkpoint_manifest(self):
        result=super().checkpoint_manifest()
        protocol=dict(result['protocol']);protocol.pop('sha256')
        protocol['coordinates']='tile50x50_plus_512_native_offsets'
        protocol['sha256']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
        result['protocol']=protocol
        result.update(network_version='set-spatial-v3',position_encoding=ENCODING,
                      input_order=['spatial','entities','resources','global'],grid=[50,50],
                      attribute_encoder='recursive-json-set-transformer',spatial_assignment='native-anchor',
                      numeric_encoding='raw values: signed-log1p, bounded ratio, zero bit',
                      spatial_windows=[10,10],frontend_parameters='four independent parameter sets')
        if self.config.spatial_grid_size==50:
            result['architecture'].pop('spatial_grid_size',None)
        else:
            result['fusion_grid']=[10,10]
            result['spatial_reduction']='mean-5x5-after-local-interaction'
            result['position_features']='fused-region-plus-fine-cell-sinusoidal'
        if self.config.recursive_encoder=='transformer':
            result['architecture'].pop('recursive_encoder',None)
        else:
            result.update(network_version='set-spatial-v3-light',attribute_encoder='recursive-json-gated-pooling-v1')
        if self.config.attribute_encoding=='json':result['architecture'].pop('attribute_encoding',None)
        else:result['attribute_encoder']='typed-slots-gated-pooling-v1-known-symbols-byte-fallback'
        if self.config.spatial_pooling=='mean':result['architecture'].pop('spatial_pooling',None)
        else:result['spatial_reduction']='half-mean-half-learned-softmax-5x5-after-local-interaction'
        if self.config.frontend_sharing=='independent':result['architecture'].pop('frontend_sharing',None)
        else:result['frontend_parameters']='one recursive encoder shared by entities, resources, globals and action candidates; independent spatial encoder'
        if self.config.pre_fusion_interaction:
            # Preserve exact legacy manifests/checkpoint reconstruction.
            result['architecture'].pop('pre_fusion_interaction',None)
        else:
            result['pre_fusion_interaction']='none after branch encoding'
            result['branch_transformer_layers']=dict(resource=0,spatial_local=0,spatial_cell_aggregation=1)
            result['spatial_windows']=None
            if self.config.spatial_pooling=='weighted':
                result['spatial_reduction']='half-mean-half-learned-softmax-5x5-direct-from-cell-encoding'
        if not self.config.fusion_scene_token:result['architecture'].pop('fusion_scene_token',None)
        if not self.config.candidate_identity_residual:result['architecture'].pop('candidate_identity_residual',None)
        else:result['candidate_fusion']='shared-complete-object-identity-residual-after-candidate-decoder-v1'
        if not self.config.adaptive_candidate_fusion:result['architecture'].pop('adaptive_candidate_fusion',None)
        else:
            result['candidate_fusion']='context-conditioned-complete-object-identity-residual-v10'
            result['candidate_fusion_gain']='2*sigmoid(shared linear(context, complete object)); zero initialization gives the unchanged unit residual; complete scene context remains additive'
        if not self.config.attribute_record_mlp:result['architecture'].pop('attribute_record_mlp',None)
        if not self.config.owner_detail_gate:result['architecture'].pop('owner_detail_gate',None)
        else:result['owner_detail_fusion']='shared 1+tanh(linear(basic)) channel gain on complete pooled details before direct-basic residual; zero initialization gives unit gain; anchorless contexts unchanged'
        if not self.config.relation_object_pooling:result['architecture'].pop('relation_object_pooling',None)
        if not self.config.status_separated_pooling:result['architecture'].pop('status_separated_pooling',None)
        if not self.config.joint_object_fusion:result['architecture'].pop('joint_object_fusion',None)
        if not self.config.owner_field_pooling:result['architecture'].pop('owner_field_pooling',None)
        if not self.config.v2_control_details:result['architecture'].pop('v2_control_details',None)
        if not self.config.v2_scene_fusion:result['architecture'].pop('v2_scene_fusion',None)
        else:
            result['scene_fusion']='three-pre-norm-transformer-layers-without-source-embeddings-coordinate-bypass-or-final-normalization-v9'
            result['scene_coordinate_input']='complete canonical basics and recursive attributes; no duplicate xy projection'
        if self.config.frontend_mode=='generic':result['architecture'].pop('frontend_mode',None)
        else:result['hybrid_frontend']='shared-v2-typed-core-plus-full-v3-detail-residual-v1'
        if self.config.frontend_mode in ('hybrid_compact','object_core'):
            result['hybrid_frontend']='shared-v2-typed-core-plus-complete-semantic-object-detail-v3'
            result['attribute_encoder']='complete-typed-object-gated-pooling-v3-unified-edge-slots'
            result['identity_encoding']='exact embeddings for registered catalog IDs and symbols; UTF8 fallback for unknown symbols'
        if self.config.spatial_branch:
            result['architecture'].pop('spatial_branch',None)
        else:
            result.update(spatial_branch=False,input_order=['entities','resources','global'],grid=None,fusion_grid=None,
                spatial_assignment=None,spatial_windows=None,spatial_reduction=None,
                branch_transformer_layers=dict(resource=0,spatial_local=0,spatial_cell_aggregation=0),
                frontend_parameters='one recursive encoder shared by entities, resources, globals and action candidates',
                position_features='coordinate-query-cross-attention-to-full-fused-scene')
        if self.config.frontend_mode in ('hybrid','hybrid_compact','object_core'):
            result['frontend_parameters']='shared typed core plus one complete shared recursive detail encoder; per-channel detail residual and shared global-control projection'
            result['core_numeric_encoding']='v2 observable normalized numeric features; complete raw numeric and metadata values retained by the detail encoder'
        if self.config.frontend_mode=='object_core':
            result['hybrid_frontend']='unified-semantic-objects-with-per-object-direct-basic-residual-all-status-direct-global-v6'
            result['attribute_encoder']='complete-typed-object-unified-slots-with-direct-basic-residual-all-status-direct-global-v6'
            result['frontend_parameters']='one shared complete semantic encoder for all roots and nested objects; direct basic features bypass full-detail aggregation at every typed object'
            result['core_numeric_encoding']='canonical observable BASE_KEYS plus known flags; all other attributes and children retained by complete semantic encoding'
            from .typed_entity_tensorizer import BASE_KEYS
            result['basic_fields']=list(BASE_KEYS)
            result['attribute_statuses']='known, unknown and not_applicable records retained explicitly; only non-observable values become null'
            result['basic_scope']='same per-object rule at every depth; objects without a basic anchor retain full-strength complete details'
            result['global_encoding']='complete typed global context enters fusion directly; complete control JSON is retained in a learned residual alongside direct phase/control features'
        if self.config.fusion_scene_token:
            result['input_order']=['scene','entities','resources','global']
            result['fusion_control']='independent learned control token plus phase embedding and direct controls; complete global observed attributes remain separate'
        if self.config.attribute_record_mlp:
            result['attribute_encoder']='complete-key32-value32-metadata8-shared-record-mlp-object-core-v8'
            result['attribute_record_channels']=dict(name=32,branch=8,status=8,value_type=8,value=32)
            result['attribute_record_scope']='all five complete record roles; nested values encoded recursively; one shared field network at every object depth; no generic constant marker added to field records'
        if self.config.relation_object_pooling:
            result['attribute_encoder']='shared-complete-records-and-relation-preserving-object-pooling-v12' if self.config.attribute_record_mlp else 'shared-complete-fields-and-relation-preserving-object-pooling-v16'
            result['object_relation_groups']=['static attributes','configuration attributes','dynamic attributes','unknown-branch attributes','child objects','complete identity and counts']
            result['object_relation_scope']='exact partition of all typed-object edges, sum/sqrt(count), one shared group MLP and six-group fusion at every depth; generic JSON fallback unchanged; direct basics retained'
        if self.config.status_separated_pooling:
            result['attribute_encoder']='complete-shared-object-known-status-main-plus-complete-nonknown-residual-v13'
            result['status_pooling']='all original typed-object edges partitioned once; known attributes, identity and children in main stream; all nonknown/future-status records in complete learned residual; same gated aggregation parameters for both streams'
        if self.config.joint_object_fusion:
            result['attribute_encoder']='complete-shared-object-basic-detail-joint-residual-v14'
            result['object_joint_fusion']='shared 2D-to-D-to-D SiLU residual over basics and scaled complete detail before basic normalization at every anchored typed object; zero-initialized final projection preserves exact baseline initialization; anchorless full-detail contexts unchanged'
        if self.config.owner_field_pooling:
            result['attribute_encoder']='complete-shared-object-owner-conditioned-member-pooling-v15'
            result['owner_field_pooling']='shared zero-initialized D-to-D basic query offsets each member sigmoid gate before full object aggregation; complete unweighted and gated sums, counts and all source records retained; shared rule at every anchored object depth, generic/anchorless pooling unchanged'
        if self.config.frontend_mode=='v2':
            result.update(hybrid_frontend=None,attribute_encoder='original-v2-shared-typed-branch-child-joint-fusion',
                frontend_parameters='one original TypedEntityEncoder shared by all scene roots and candidates',
                input_order=['scene','entities','resources','global'],
                numeric_encoding='original observable canonical values; no generic raw JSON detail path',
                fusion_control='original zero-initialized scene plus phase embedding and9-to256-to128 GELU controls',
                scene_fusion='original three-layer pre-norm Transformer without final LayerNorm, xy bypass or source embeddings',
                input_coverage='diagnostic typed baseline: current registered fields/statuses and recursive children retained; generic raw JSON detail coverage not claimed')
        if self.config.v2_control_details:
            result['control_detail_encoding']='complete control context JSON plus phase and command_budget; shared32D gated encoder, zero-initialized32-to128 scene residual, no extra Transformer'
            result['input_coverage']='registered typed fields/statuses/recursive children plus complete control context JSON; arbitrary typed raw payload expansion remains a separate increment'
        return result
