"""Architecture v3: spatial, entity bypass, resources, global; width 128.

No ordinal object-list positions. Spatial anchors and within-cell coordinates
are explicit. Native masks are outputs constraints, not hand-designed map input.
"""
import pickle
import zlib
import math
from collections import OrderedDict
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .v3_set_encoder import RecursiveSetEncoder,GatedRecursiveEncoder,SetTransformer,typed_json,sinusoidal


def coordinates(node):
    if not isinstance(node,dict):return _blob_coordinates(node.blob,bool(node.digest))
    return _attribute_coordinates(node['attributes'])


@lru_cache(maxsize=32768)
def _blob_coordinates(blob,compressed):
    # Immutable attribute content is shared across observations, replay epochs
    # and learner replicas. Retain only the two coordinates, never full JSON.
    return _attribute_coordinates(pickle.loads(zlib.decompress(blob) if compressed else blob))


def _attribute_coordinates(attrs):
    values={a['key']:a['value'] for a in attrs if a['status']=='known'}
    if 'x' not in values or 'y' not in values:return None
    # /50 transport is not exactly reversible in binary floating point:
    # e.g. (29/50)*50 may be 28.999999999999996. Recover the native
    # integer lattice before floor/bucketing, rather than shifting a boundary.
    return tuple(round(float(values[k])*50*512)/512 for k in ('x','y'))


@lru_cache(maxsize=256)
def spatial_layout(positions):
    """Immutable-input layout; HP/type/weights never affect cell membership."""
    which=[];absolute=[];cells={}
    for index,xy in enumerate(positions):
        if xy is None:continue
        x,y=xy
        if not math.isfinite(x) or not math.isfinite(y):raise ValueError('Nonfinite entity coordinate')
        which.append(index);absolute.append((x/50,y/50))
        if 0<=x<50 and 0<=y<50:
            cells.setdefault(int(y)*50+int(x),[]).append((index,(x%1,y%1)))
    occupied=sorted(cells);members=[];relative=[];counts=[]
    for cell in occupied:
        counts.append(len(cells[cell]))
        for index,xy in cells[cell]:members.append(index);relative.append(xy)
    return (np.asarray(which,dtype=np.int64),np.asarray(absolute,dtype=np.float64).reshape(-1,2),
        np.asarray(occupied,dtype=np.int64),np.asarray(members,dtype=np.int64),
        np.asarray(relative,dtype=np.float64).reshape(-1,2),np.asarray(counts,dtype=np.int64))


def batch_spatial_layout(positions,esizes):
    columns=[[] for _ in range(6)];offset=0
    for batch,(xy,size) in enumerate(zip(positions,esizes)):
        if len(xy)!=size:raise ValueError('Spatial entity count mismatch')
        which,absolute,occupied,members,relative,counts=spatial_layout(xy)
        values=(which+offset,absolute,occupied+batch*2500,members+offset,relative,counts)
        for column,value in zip(columns,values):column.append(value)
        offset+=size
    values=[np.concatenate(column,axis=0) for column in columns]
    return (*values[:5],values[5].tolist())


class V3Backbone(nn.Module):
    def __init__(self,config):
        super().__init__();d=config.width;self.width=d
        self.spatial_grid_size=getattr(config,'spatial_grid_size',50)
        self.spatial_pooling=getattr(config,'spatial_pooling','mean')
        self.pre_fusion_interaction=getattr(config,'pre_fusion_interaction',True)
        self.spatial_branch=getattr(config,'spatial_branch',True)
        arguments=dict(width=d,heads=config.attention_heads,layers=1,feedforward=config.feedforward)
        encoder=GatedRecursiveEncoder if getattr(config,'recursive_encoder','transformer')=='gated' else RecursiveSetEncoder
        if getattr(config,'frontend_mode','generic')=='hybrid_compact':
            from .semantic_object_encoder import SemanticObjectEncoder
            encoder=SemanticObjectEncoder
        if getattr(config,'frontend_mode','generic')=='object_core':
            from .semantic_object_encoder import ObjectCoreEncoder,AttributeRecordEncoder,RelationObjectEncoder,RelationCoreObjectEncoder
            encoder=AttributeRecordEncoder if getattr(config,'attribute_record_mlp',False) else ObjectCoreEncoder
            if getattr(config,'relation_object_pooling',False):encoder=RelationObjectEncoder if getattr(config,'attribute_record_mlp',False) else RelationCoreObjectEncoder
            if getattr(config,'status_separated_pooling',False):
                from .semantic_object_encoder import StatusSeparatedObjectEncoder
                encoder=StatusSeparatedObjectEncoder
            if getattr(config,'owner_field_pooling',False):
                from .semantic_object_encoder import OwnerFieldObjectEncoder
                encoder=OwnerFieldObjectEncoder
        frontend_arguments=dict(arguments)
        if getattr(config,'frontend_mode','generic')=='object_core':
            frontend_arguments['owner_detail_gate']=getattr(config,'owner_detail_gate',False)
            frontend_arguments['joint_object_fusion']=getattr(config,'joint_object_fusion',False)
        if issubclass(encoder,GatedRecursiveEncoder):frontend_arguments['typed_attributes']=getattr(config,'attribute_encoding','json')=='typed'
        self.frontend_sharing=getattr(config,'frontend_sharing','independent')
        if self.frontend_sharing=='shared':
            self.shared_encoder=encoder(**frontend_arguments)
            # Keep the former three frontends' total cache budget. Storage is
            # allocated on demand; sharing must not evict PPO inputs earlier.
            self.shared_encoder.cache_limit*=3
            self.shared_encoder.feature_cache_capacity*=3
            self.shared_encoder.max_nodes*=3
        else:
            self.entity_encoder=encoder(**frontend_arguments)
            self.resource_encoder=encoder(**frontend_arguments)
            self.global_encoder=encoder(**frontend_arguments)
        self.frontend_mode=getattr(config,'frontend_mode','generic')
        self.fusion_scene_token=getattr(config,'fusion_scene_token',False)
        if self.frontend_mode in ('hybrid','hybrid_compact'):
            from .typed_entity_encoder import TypedEntityEncoder
            from coc_battle.entity_schema import type_vocabulary
            self.core_encoder=TypedEntityEncoder(max(type_vocabulary().values(),default=0)+1,d)
            self.detail_scale=nn.Parameter(torch.full((d,),.1))
            self.hybrid_norm=nn.LayerNorm(d)
        if self.frontend_mode in ('hybrid','hybrid_compact','object_core'):
            self.control_core=nn.Sequential(nn.Linear(9,d),nn.SiLU(),nn.Linear(d,d))
            if self.frontend_mode=='object_core':self.control_detail_scale=nn.Parameter(torch.full((d,),.1))
            if self.fusion_scene_token:
                self.scene_token=nn.Parameter(torch.empty(1,1,d));nn.init.normal_(self.scene_token,std=.02)
                self.scene_phase=nn.Embedding(2,d)
        self.spatial_encoder=SetTransformer(**arguments) if self.spatial_branch else None
        if self.spatial_branch and self.spatial_pooling=='weighted':
            self.region_score=nn.Linear(d,1,bias=False)
            nn.init.zeros_(self.region_score.weight)
        self.xy=nn.Sequential(nn.Linear(2,d),nn.GELU(),nn.Linear(d,d))
        layer=lambda:nn.TransformerEncoderLayer(d,config.attention_heads,config.feedforward,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.resource_interaction=nn.TransformerEncoder(layer(),1,norm=nn.LayerNorm(d),enable_nested_tensor=False) if self.pre_fusion_interaction else nn.Identity()
        self.spatial_interaction=nn.TransformerEncoder(layer(),1,norm=nn.LayerNorm(d),enable_nested_tensor=False) if self.pre_fusion_interaction else nn.Identity()
        self.encoder=nn.TransformerEncoder(layer(),config.encoder_layers,norm=nn.LayerNorm(d),enable_nested_tensor=False)
        self.source=nn.Embedding(4,d)
        self.v2_scene_fusion=getattr(config,'v2_scene_fusion',False)
        if self.v2_scene_fusion:
            # Construct then remove to preserve the seeded initialization of
            # every common encoder, decoder and business-head parameter.
            self.encoder.norm=None
            self.source=None
            self.xy=None
        if getattr(config,'candidate_identity_residual',False):
            from coc_battle.unified_actions import FIELDS
            # A unit residual introduces no extra RNG draws. All parameters
            # shared with the control retain exactly the same seeded start.
            self.candidate_field_roles=nn.Parameter(torch.ones(len(FIELDS),d))
            self.candidate_identity_scale=nn.Parameter(torch.ones(d))
            self.candidate_fusion_norm=nn.LayerNorm(d)
        self.candidate_context_gate=None
        if getattr(config,'adaptive_candidate_fusion',False):
            # New weights start at zero without consuming the common model's
            # seeded RNG stream. Gain=2*sigmoid(0)=1 keeps the exact control.
            with torch.random.fork_rng(devices=[]):
                self.candidate_context_gate=nn.Linear(2*d,d,device='cpu')
                nn.init.zeros_(self.candidate_context_gate.weight)
                nn.init.zeros_(self.candidate_context_gate.bias)
        self.last_layout=None
        # Spatial windows (10x10): preserve all 2500 tokens without a dense
        # spatial self-attention matrix. Global interaction follows in fusion.
        grid=torch.stack(torch.meshgrid(torch.arange(50),torch.arange(50),indexing='ij'),-1)
        self.register_buffer('grid_xy',grid[..., [1,0]].reshape(2500,2).float(),persistent=False)

    @property
    def device(self):return (self.source.weight if self.source is not None else self.scene_token).device

    def __getattr__(self,name):
        # Register shared weights once so state_dict and optimizer state have
        # one canonical copy, while existing branch/candidate access stays valid.
        if name in ('entity_encoder','resource_encoder','global_encoder'):
            shared=self.__dict__.get('_modules',{}).get('shared_encoder')
            if shared is not None:return shared
        return super().__getattr__(name)

    def frontend_encoders(self):
        if self.frontend_sharing=='shared':return (('shared',self.shared_encoder),)
        return (('entity',self.entity_encoder),('resource',self.resource_encoder),('global',self.global_encoder))

    def clear_inference_cache(self):
        self._spatial_signature=None;self._spatial_features=OrderedDict()
        for _,encoder in self.frontend_encoders():
            encoder._inference_signature=None

    def begin_training_inputs(self):
        for _,encoder in self.frontend_encoders():encoder.begin_training_inputs()
        if self.frontend_mode in ('hybrid','hybrid_compact'):self.core_encoder.begin_training_inputs()
        self._spatial_inputs={};self._spatial_bytes=0;self._spatial_hits=0

    def end_training_inputs(self):
        result={name:encoder.end_training_inputs() for name,encoder in self.frontend_encoders()}
        if self.frontend_mode in ('hybrid','hybrid_compact'):result['core']=self.core_encoder.end_training_inputs()
        result['spatial']=dict(bytes=getattr(self,'_spatial_bytes',0),hits=getattr(self,'_spatial_hits',0))
        self._spatial_inputs=None
        return result

    def forward(self,obs):return self.forward_batch([obs])[0]

    def forward_batch(self,observations):
        memory,valid,_=self.forward_with_candidates(observations,())
        return memory,valid

    def forward_with_candidates(self,observations,candidate_nodes):
        """Encode complete scene and candidate roots in one shared frontend.

        Candidate rows retain their supplied order and multiplicity. Their raw
        frontend vectors bypass scene resource/spatial interaction, exactly as
        a separate resource_encoder.encode_typed call would.
        """
        from torch.nn.utils.rnn import pad_sequence
        b=len(observations)
        if not b:raise ValueError('Empty scene batch')
        candidate_nodes=list(candidate_nodes)
        eroots=[];rroots=[];esizes=[];rsizes=[];global_roots=[];context_roots=[]
        for o in observations:
            p=o['typed_entities'];e=list(p['entities']);r=list(p['resources'])
            eroots.extend(e);rroots.extend(r);esizes.append(len(e));rsizes.append(len(r))
            c=dict(o.get('context',{}),phase=o['phase'],command_budget=o.get('command_budget',0))
            if self.frontend_mode=='object_core':
                context_roots.append(p['context']);global_roots.append(c)
            else:global_roots.append({'battle':typed_json([p['context']],cache=self.global_encoder._json,owner=self.global_encoder)[0],'control':c})
        # One encoder invocation across the WHOLE batch: shared static roots
        # and candidate definitions are deduplicated before GPU evaluation.
        if self.frontend_sharing=='shared':
            if self.frontend_mode=='object_core':
                encoded=self.shared_encoder.encode_mixed(eroots+rroots+candidate_nodes+context_roots,global_roots)
                ent,res,candidate_encoded,globals_,control_details=encoded.split((len(eroots),len(rroots),len(candidate_nodes),b,b))
            else:
                encoded=self.shared_encoder.encode_mixed(eroots+rroots+candidate_nodes,global_roots)
                ent,res,candidate_encoded,globals_=encoded.split((len(eroots),len(rroots),len(candidate_nodes),len(global_roots)))
        else:
            ent=self.entity_encoder.encode_typed(eroots)
            res=self.resource_encoder.encode_typed(rroots)
            globals_=self.global_encoder(global_roots,cache_key=('global',pickle.dumps(global_roots,protocol=5)))
            candidate_encoded=self.resource_encoder.encode_typed(candidate_nodes)
        if self.frontend_mode in ('hybrid','hybrid_compact'):
            roots=eroots+rroots+candidate_nodes+[o['typed_entities']['context'] for o in observations]
            from .hybrid_frontend import core_projection
            core=self.core_encoder(core_projection(roots,self.core_encoder))
            details=torch.cat((ent,res,candidate_encoded,globals_),0)
            combined=self.hybrid_norm(core+self.detail_scale*details)
            ent,res,candidate_encoded,globals_=combined.split((len(eroots),len(rroots),len(candidate_nodes),len(global_roots)))
        if self.frontend_mode in ('hybrid','hybrid_compact','object_core'):
            controls=[]
            for o in observations:
                c=o.get('context',{});r=c.get('remaining_seconds')
                controls.append([float(o['phase']=='battle'),o.get('command_budget',0)/100,c.get('clock',0)/16000,float('clock' in c),(r or 0)/210,float(r is not None),float(c.get('preparation',False)),c.get('super_troop_limit',0)/2,c.get('active_super_types',0)/2])
            control=self.entity_encoder.tensor(('hybrid-controls',tuple(map(tuple,controls))),controls,globals_.dtype)
            control_features=self.control_core(control)
            if not self.fusion_scene_token:
                globals_=globals_+control_features
                if self.frontend_mode=='object_core':globals_=globals_+self.control_detail_scale*control_details
        if len(res) and self.pre_fusion_interaction:
            maxr=max(rsizes)
            chunks=list(torch.split(res,rsizes));padded=pad_sequence(chunks,batch_first=True)
            # Empty resource sets get a safe masked dummy to avoid all-masked
            # softmax; it is discarded and never enters the fused memory.
            safe=[max(1,n) for n in rsizes]
            valid=self.entity_encoder.tensor(('resource-valid',tuple(rsizes)),
                lambda:np.arange(maxr)[None]<np.asarray(safe)[:,None],torch.bool)
            padded=self.resource_interaction(padded,src_key_padding_mask=~valid)
            res=torch.cat([padded[i,:n] for i,n in enumerate(rsizes)])
        if self.spatial_branch:
            bypass,spatial=self.spatial_batch(observations,ent,esizes)
        else:
            bypass=self.entity_position_bypass(observations,ent,esizes)
            spatial=ent.new_empty((b,0,self.width))
        padded,valid=self.assemble_scene(spatial,bypass,res,globals_,esizes,rsizes)
        if self.fusion_scene_token:
            phases=tuple(int(o['phase']=='battle') for o in observations)
            phase=self.entity_encoder.tensor(('hybrid-phase',phases),phases,torch.long)
            scene=self.scene_token.expand(b,-1,-1)+self.scene_phase(phase)[:,None]+control_features[:,None]
            if self.frontend_mode=='object_core':scene=scene+self.control_detail_scale*control_details[:,None]
            padded=torch.cat((scene,padded),1)
            valid=torch.cat((valid.new_ones((b,1)),valid),1)
        self.last_layout=dict(spatial=self.spatial_grid_size**2 if self.spatial_branch else 0,entities=esizes[-1],resources=rsizes[-1],global_tokens=1)
        if self.fusion_scene_token:self.last_layout['scene_tokens']=1
        return self.encoder(padded,src_key_padding_mask=~valid),valid,candidate_encoded

    def entity_position_bypass(self,observations,ent,esizes):
        """Retain the explicit coordinate path without constructing any grid."""
        if self.v2_scene_fusion:return ent
        positions=tuple(tuple(coordinates(n) for n in o['typed_entities']['entities']) for o in observations)
        which=[];absolute=[];offset=0
        for xy,size in zip(positions,esizes):
            if len(xy)!=size:raise ValueError('Entity count mismatch')
            for index,point in enumerate(xy):
                if point is None:continue
                x,y=point
                if not math.isfinite(x) or not math.isfinite(y):raise ValueError('Nonfinite entity coordinate')
                which.append(offset+index);absolute.append((x/50,y/50))
            offset+=size
        if not which:return ent
        key=('entity-position-bypass',positions)
        ids=self.entity_encoder.tensor((key,'ids'),which,torch.long)
        xy=self.entity_encoder.tensor((key,'xy'),absolute,ent.dtype)
        return ent.index_add(0,ids,self.xy(xy).to(ent.dtype))

    def fuse_candidate_contexts(self,contexts,object_values,tensor):
        """Keep candidate identity beside scene context, before existing heads.

        The normal decoder still reads every token and the complete scene.
        This additional path uses the same complete encoded objects, without
        blending their identities with operation/source token embeddings first.
        Repeated objects and field ownership retain separate occurrence edges.
        """
        selected=tensor('identity_tokens')
        values=object_values.index_select(0,selected)
        fields=tensor('fields').index_select(0,selected)
        values=values*self.candidate_field_roles.index_select(0,fields).to(values.dtype)
        lengths=tensor('identity_lengths')
        identity=torch.segment_reduce(values,'sum',lengths=lengths,unsafe=True)
        counts=tensor('identity_lengths',contexts.dtype)
        identity=identity/counts.clamp_min(1).sqrt()[:,None]
        if self.candidate_context_gate is not None:
            gain=2*torch.sigmoid(self.candidate_context_gate(torch.cat((contexts,identity),-1)))
            identity=identity*gain
        return self.candidate_fusion_norm(contexts+self.candidate_identity_scale*identity)

    def assemble_scene(self,spatial,entities,resources,globals_,esizes,rsizes):
        # Preserve each scene's spatial/entity/resource/global order while
        # applying source embeddings to whole branches, not one GPU op per row.
        b,s,d=spatial.shape
        lengths=[s+e+r+1 for e,r in zip(esizes,rsizes)];n=max(lengths)
        key=('scene-assembly',s,tuple(esizes),tuple(rsizes))
        def destinations():
            e=np.asarray(esizes,dtype=np.int64);r=np.asarray(rsizes,dtype=np.int64)
            rows=np.arange(b)*n;entity_offsets=np.cumsum(e)-e;resource_offsets=np.cumsum(r)-r
            return np.concatenate((
                (rows[:,None]+np.arange(s)[None,:]).reshape(-1),
                np.repeat(rows+s-entity_offsets,e)+np.arange(len(entities)),
                np.repeat(rows+s+e-resource_offsets,r)+np.arange(len(resources)),
                rows+np.asarray(lengths)-1))
        dest=self.entity_encoder.tensor((key,'dest'),destinations,torch.long)
        valid=self.entity_encoder.tensor((key,'valid'),lambda:np.arange(n)[None]<np.asarray(lengths)[:,None],torch.bool)
        if self.v2_scene_fusion:
            flat=torch.cat((spatial.reshape(-1,d),entities,resources,globals_),0)
        else:
            flat=torch.cat((spatial.reshape(-1,d)+self.source.weight[0],entities+self.source.weight[1],
                            resources+self.source.weight[2],globals_+self.source.weight[3]),0)
        padded=flat.new_zeros((b*n,d)).index_copy(0,dest,flat).reshape(b,n,d)
        return padded,valid

    def spatial_compute(self,observations,ent,esizes):
        b=len(observations)
        cache=getattr(self,'_spatial_inputs',None)
        key=tuple(tuple(coordinates(n) for n in o['typed_entities']['entities']) for o in observations)
        metadata=cache.get(key) if cache is not None else None
        if metadata is not None:self._spatial_hits+=1
        else:
            metadata=batch_spatial_layout(key,esizes)
            size=len(pickle.dumps(metadata,protocol=5))
            if cache is not None and self._spatial_bytes+size<=32*1024**2:
                cache[key]=metadata;self._spatial_bytes+=size
        which,absolute,occupied,members,relative,counts=metadata
        def spatial_tensor(name,values,dtype=None):
            return self.entity_encoder.tensor(('spatial',key,name),values,dtype)
        def spatial_constant(name,build):
            return self.entity_encoder.constant(('spatial',key,name),build)
        bypass=ent
        if len(which):
            ix=spatial_tensor('which',which,torch.long)
            bypass=ent.index_add(0,ix,self.xy(spatial_tensor('absolute',absolute,ent.dtype)).to(ent.dtype))
        values=ent.new_empty((0,self.width))
        if len(members):
            ix=spatial_tensor('members',members,torch.long)
            values=ent[ix]+self.xy(spatial_tensor('relative',relative,ent.dtype))
        pooled=self.spatial_encoder(values,sizes=[0]+counts,tensor=spatial_tensor,constant=spatial_constant)
        spatial=pooled[:1].expand(b*2500,-1).clone()
        if len(occupied):spatial=spatial.index_copy(0,spatial_tensor('occupied',occupied,torch.long),pooled[1:])
        def grid_position():
            xy=self.grid_xy.to(dtype=spatial.dtype)
            return torch.cat((sinusoidal(xy[:,0],self.width//2),sinusoidal(xy[:,1],self.width//2)),-1)
        pos=self.entity_encoder.constant(('spatial-grid-position',spatial.dtype,self.width),grid_position)
        spatial=spatial.reshape(b,2500,self.width)+pos[None]
        if self.pre_fusion_interaction:
            windows=spatial.reshape(b,5,10,5,10,self.width).permute(0,1,3,2,4,5).reshape(b*25,100,self.width)
            windows=self.spatial_interaction(windows)
            spatial=windows.reshape(b,5,5,10,10,self.width).permute(0,1,3,2,4,5).reshape(b,2500,self.width)
        spatial=self.reduce_spatial(spatial)
        return bypass,spatial

    def reduce_spatial(self,spatial):
        if self.spatial_grid_size==50:return spatial
        # Every fine cell participates; row-major 5x5 regions retain the
        # locally contextualized features and their fine position encodings.
        b=spatial.shape[0]
        if self.spatial_pooling=='weighted':
            regions=spatial.reshape(b,10,5,10,5,self.width).permute(0,1,3,2,4,5).reshape(b,100,25,self.width)
            scores=self.region_score(regions).float()
            # Uniform half retains every cell; zero scores start at the old
            # mean pooling. No extra spatial tokens or attention layer.
            weights=.5*torch.softmax(scores,dim=2)+.5/25
            return (regions.float()*weights).sum(2).to(spatial.dtype)
        return spatial.reshape(b,10,5,10,5,self.width).mean(dim=(2,4)).reshape(b,100,self.width)

    def spatial_batch(self,observations,ent,esizes):
        # These branches depend only on entities, not on changing draft hands.
        # Reuse their learned outputs ONLY without gradients, with full weight,
        # precision, mode and entity-content invalidation.
        if torch.is_grad_enabled():
            return self.spatial_compute(observations,ent,esizes)
        signature=(tuple((p.data_ptr(),p._version) for p in self.parameters()),
                   self.training,torch.is_inference_mode_enabled(),
                   torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
                   torch.get_float32_matmul_precision(),
                   torch.get_autocast_dtype(self.device.type) if torch.is_autocast_enabled(self.device.type) else None)
        if getattr(self,'_spatial_signature',None)!=signature:
            self._spatial_signature=signature;self._spatial_features=OrderedDict()
        cache=self._spatial_features
        keys=[tuple(getattr(n,'digest',b'') or pickle.dumps(n,protocol=5) for n in o['typed_entities']['entities']) for o in observations]
        chunks=torch.split(ent,esizes);results=[None]*len(observations);missing=[]
        for i,key in enumerate(keys):
            if key in cache:
                cache.move_to_end(key);results[i]=cache[key]
            else:missing.append(i)
        if missing:
            bypass,spatial=self.spatial_compute([observations[i] for i in missing],torch.cat([chunks[i] for i in missing]),[esizes[i] for i in missing])
            parts=torch.split(bypass,[esizes[i] for i in missing])
            for j,i in enumerate(missing):
                # Clone individual rows so cached entries cannot retain a whole
                # previous batch allocation. 64 entries bound device memory.
                results[i]=(parts[j].clone(),spatial[j].clone())
                cache[keys[i]]=results[i];cache.move_to_end(keys[i])
                while len(cache)>64:cache.popitem(last=False)
        return torch.cat([r[0] for r in results]),torch.stack([r[1] for r in results])

    def _apply(self,fn,recurse=True):
        result=super()._apply(fn,recurse=recurse)
        self._spatial_signature=None;self._spatial_features=OrderedDict()
        return result
