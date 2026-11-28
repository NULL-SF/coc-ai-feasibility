"""Original V2 typed encoding and scene fusion behind the parallel actor API.

This diagnostic baseline retains the current observable schema and every typed
record. It intentionally does not claim the complete generic JSON/raw-detail
coverage of V3. No filtering projection or historical schema rollback occurs.
"""
from collections import OrderedDict
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from .unified_policy import UnifiedBackbone
from coc_battle.entity_schema import registry_manifest


class V2InputView:
    """Adapt immutable position constants to the actor input-cache interface."""
    def __init__(self,encoder):self.encoder=encoder;self.constants=OrderedDict()
    def _retain(self,key,result):
        if isinstance(result,torch.Tensor) and result.requires_grad:raise ValueError('Only immutable raw inputs may be cached')
        if result.numel()*result.element_size()<=8*1024**2:
            self.constants[key]=result
            while len(self.constants)>32 or sum(x.numel()*x.element_size() for x in self.constants.values())>8*1024**2:self.constants.popitem(last=False)
        return result
    def tensor(self,key,build,dtype=torch.float32):
        cache_key=(str(self.encoder.device),dtype,key)
        if cache_key in self.constants:
            self.constants.move_to_end(cache_key);return self.constants[cache_key]
        value=build() if callable(build) else build
        if isinstance(value,torch.Tensor) and value.requires_grad:raise ValueError('Only immutable raw inputs may be cached')
        return self._retain(cache_key,torch.as_tensor(value,dtype=dtype,device=self.encoder.device))
    def constant(self,key,build):
        cache_key=(str(self.encoder.device),'constant',key)
        if cache_key in self.constants:
            self.constants.move_to_end(cache_key);return self.constants[cache_key]
        return self._retain(cache_key,build())
    def encode_typed(self,roots):return self.encoder(roots)


class V2EncodingBackbone(UnifiedBackbone):
    def __init__(self, original, *, control_details=False):
        # Reuse the exact V2 backbone built by UnifiedAttackPolicy.__init__.
        # No second initialization, extra embeddings, normalization or RNG draws.
        nn.Module.__init__(self)
        self.typed_encoder=original.typed_encoder
        self.phase=original.phase
        self.scene=original.scene
        self.control=original.control
        self.encoder=original.encoder
        self._input_view=V2InputView(self.typed_encoder)
        self.control_detail_encoder=None;self.control_detail_projection=None
        if control_details:
            from .v3_set_encoder import GatedRecursiveEncoder
            with torch.random.fork_rng(devices=[]):
                self.control_detail_encoder=GatedRecursiveEncoder(width=32,heads=4,layers=1,feedforward=64)
                self.control_detail_encoder.fp32_forward=True
                self.control_detail_projection=nn.Linear(32,self.scene.shape[-1],device='cpu')
                nn.init.zeros_(self.control_detail_projection.weight)
                nn.init.zeros_(self.control_detail_projection.bias)

    @property
    def shared_encoder(self):return self.typed_encoder
    @property
    def entity_encoder(self):return self._input_view
    @property
    def resource_encoder(self):return self._input_view
    @property
    def global_encoder(self):return self._input_view

    def begin_training_inputs(self):
        self.typed_encoder.begin_training_inputs()
        if getattr(self,'control_detail_encoder',None) is not None:self.control_detail_encoder.begin_training_inputs()
    def end_training_inputs(self):
        result={'shared':self.typed_encoder.end_training_inputs(),'spatial':{'bytes':0,'hits':0}}
        if getattr(self,'control_detail_encoder',None) is not None:result['control_detail']=self.control_detail_encoder.end_training_inputs()
        return result
    def clear_inference_cache(self):
        self.typed_encoder._cache_signature=None
        self._input_view.constants.clear()
        if getattr(self,'control_detail_encoder',None) is not None:self.control_detail_encoder._inference_signature=None

    def forward(self,observation):return self.forward_batch([observation])[0]
    def forward_batch(self,observations):
        memory,valid,_=self.forward_with_candidates(observations,())
        return memory,valid

    def forward_with_candidates(self,observations,candidate_nodes):
        if not observations:raise ValueError('Empty scene batch')
        roots=[];sizes=[];controls=[];phases=[]
        for o in observations:
            p=o['typed_entities']
            if p['registry_hash']!=registry_manifest()['sha256']:raise ValueError('Entity registry mismatch')
            r=list(p['entities'])+list(p['resources'])+[p['context']]
            roots.extend(r);sizes.append(len(r));c=o.get('context',{});remaining=c.get('remaining_seconds')
            phases.append(int(o['phase']=='battle'))
            controls.append([float(o['phase']=='battle'),o.get('command_budget',0)/100,
                c.get('clock',0)/16000,float('clock' in c),(remaining or 0)/210,
                float(remaining is not None),float(c.get('preparation',False)),
                c.get('super_troop_limit',0)/2,c.get('active_super_types',0)/2])
        # One batched typed call; all candidate occurrences retain their order.
        # The current registry and original typed validation reject unsupported
        # input explicitly rather than silently dropping any attribute or child.
        with torch.autocast(self.device.type,enabled=False):
            encoded=self.typed_encoder(roots+list(candidate_nodes))
        scene_values=encoded[:len(roots)];candidates=encoded[len(roots):]
        phase=torch.as_tensor(phases,dtype=torch.long,device=self.device)
        control=self.control(scene_values.new_tensor(controls))
        scene=self.scene.expand(len(observations),-1,-1)+self.phase(phase)[:,None]+control[:,None]
        if getattr(self,'control_detail_encoder',None) is not None:
            # Copy the whole control object; no observation mutation or field selection.
            details=[dict(o.get('context',{}),phase=o['phase'],command_budget=o.get('command_budget',0)) for o in observations]
            encoded_details=self.control_detail_encoder(details)
            scene=scene+self.control_detail_projection(encoded_details)[:,None]
        chunks=scene_values.split(sizes)
        padded=pad_sequence([torch.cat((scene[i],values),0) for i,values in enumerate(chunks)],batch_first=True)
        lengths=torch.as_tensor(sizes,device=self.device)+1
        valid=torch.arange(padded.shape[1],device=self.device)[None]<lengths[:,None]
        return self.encoder(padded,src_key_padding_mask=~valid),valid,candidates
