"""Candidate-aligned parallel choice/quantity/position policy.

Every legal signature is known before prediction. One shared decoder computes
all candidate contexts, and no sampled choice/count is fed back into it.
The position head retains its own cell/x/y refinement, independently for every
spatial candidate, before the choice head's result is sampled or read.
"""
import math
import numpy as np
import torch
from torch import nn
from coc_battle.unified_actions import PROTOCOL, FIELDS, OPERATIONS, resolve
from coc_battle.entity_schema import registry_manifest
from coc_battle.v3_positions import ENCODING, half_mask, tile_mask, offset_masks
from .unified_policy import QuantityHead, mlp
from .unified_v3_policy import UnifiedV3Policy, UnifiedV3Config

LINEAR_WAIT='quantity-is-native-ticks-v1'
EXPONENTIAL_WAIT='index 1..9 maps to actual 8*2**(index-1) tick features'


def signature(leaf):
    return tuple((t['field'], t['value']) for t in leaf['choices'])


class PolicyScoreLinear(nn.Linear):
    """Reuse a terminal Linear's parameters with full-precision score output."""
    def __init__(self,layer):
        # No reinitialization or new RNG draw: checkpoint names, tensors and
        # parameter ownership remain exactly those of the original Linear.
        nn.Module.__init__(self)
        self.in_features=layer.in_features;self.out_features=layer.out_features
        self.weight=layer.weight;self.bias=layer.bias

    def forward(self,features):
        with torch.autocast(features.device.type,enabled=False):
            return nn.functional.linear(features.to(self.weight.dtype),self.weight,self.bias)


def coordinate_support(mask, cell=None):
    """Counts proportional to legal native descendants of each cell or x.

    The common 256**2 (cells) or 256 (x offsets) factor cancels in softmax.
    Counts describe the exact half-tile mask; no coordinates are discarded.
    """
    mask = half_mask(mask)
    if cell is None:
        return mask.reshape(50, 2, 50, 2).sum(axis=(1, 3)).reshape(-1)
    y, x = divmod(int(cell), 50)
    return np.repeat(mask[2*y:2*y+2, 2*x:2*x+2].sum(axis=0), 256)


def support_log_reference(counts):
    """Finite log reference for entropy; invalid entries contribute zero."""
    counts = np.asarray(counts)
    return np.where(counts > 0, np.log(np.maximum(counts, 1))
                    - np.log(counts.sum(axis=-1, keepdims=True)), 0).astype(np.float32)


def position_exploration(logits, entropy, log_reference):
    """Local -KL to the legal-coordinate reference, along the selected path.

    This preserves a neutral area-weighted spatial distribution. Ordinary
    categorical entropy would instead push each coarse cell toward equal mass.
    Invalid reference entries are finite zeros, avoiding zero times -infinity.
    """
    return entropy + (logits.softmax(-1) * log_reference).sum(-1)


class ParallelChoiceHead(nn.Module):
    """One head: operation mass and within-operation candidate preference."""
    def __init__(self, width):
        super().__init__()
        self.row = nn.Sequential(mlp(width, width), nn.Linear(width, 1))
        self.operation = nn.Sequential(mlp(width, width), nn.Linear(width, 1))
        self.row[-1].bias.requires_grad_(False)
        self.operation[-1].bias.requires_grad_(False)

    def forward(self, contexts, groups, counts, destinations, batch_size, max_rows):
        nops = len(OPERATIONS)
        means = contexts.new_zeros((batch_size * nops, contexts.shape[-1]))
        means = means.index_add(0, groups, contexts) / counts.clamp_min(1)[:, None]
        operation = self.operation(means).float().reshape(batch_size, nops)
        operation = operation.masked_fill(counts.reshape(batch_size, nops) == 0, -torch.inf)
        operation = operation.log_softmax(-1).reshape(-1)
        scores = self.row(contexts).float().squeeze(-1)
        # Each candidate has a unique column inside its observation. Grouping
        # softmax prevents categories with many legal objects gaining mass just
        # because they contain more rows; all scores are computed in parallel.
        table = scores.new_full((batch_size * nops * max_rows,), -torch.inf)
        table = table.index_copy(0, groups * max_rows + destinations % max_rows, scores)
        normalizer = table.reshape(batch_size * nops, max_rows).logsumexp(-1)
        return scores - normalizer.index_select(0, groups) + operation.index_select(0, groups)


class FlatChoiceHead(nn.Module):
    """One score per complete signature; normalization spans all legal rows."""
    def __init__(self, width):
        super().__init__()
        self.row = nn.Sequential(mlp(width, width), nn.Linear(width, 1))
        self.row[-1].bias.requires_grad_(False)

    def forward(self, contexts, groups, counts, destinations, batch_size, max_rows):
        # The actor places these scores in its masked per-observation table.
        # Categorical then applies one softmax, with no operation balancing.
        return self.row(contexts).float().squeeze(-1)


class ParallelQuantityHead(QuantityHead):
    """Encode actual count/duration; legacy snapshots retain indexed waits."""
    def __init__(self,width,*,encoding=LINEAR_WAIT):
        super().__init__(width)
        if encoding not in (LINEAR_WAIT,EXPONENTIAL_WAIT):raise ValueError('Unknown wait quantity encoding')
        self.encoding=encoding

    def embeddings(self, values, maximum, wait):
        if self.encoding==LINEAR_WAIT:return super().embeddings(values,maximum,wait)
        values = values.float()
        maximum = torch.as_tensor(maximum, device=values.device, dtype=values.dtype)
        wait = torch.as_tensor(wait, device=values.device, dtype=torch.bool)
        # Padded ordinary-count candidates may exceed nine. Bound only the
        # unused exponential calculation, never a sampled or executed action.
        ticks = 8. * torch.exp2((values - 1).clamp(0, 8))
        max_ticks = 8. * torch.exp2((maximum - 1).clamp(0, 8))
        return super().embeddings(torch.where(wait, ticks, values),
                                  torch.where(wait, max_ticks, maximum), wait)


class UnifiedParallelPolicy(UnifiedV3Policy):
    def __init__(self, config=None, *, probability_contract='flat-candidates-uniform-coordinates-v1',
                 head_initialization=None,wait_quantity_encoding=LINEAR_WAIT):
        if wait_quantity_encoding not in (LINEAR_WAIT,EXPONENTIAL_WAIT):raise ValueError('Unknown wait quantity encoding')
        if probability_contract not in ('flat-candidates-uniform-coordinates-v1','operation-balanced-hierarchical-v1'):
            raise ValueError('Unknown parallel probability contract')
        flat = probability_contract == 'flat-candidates-uniform-coordinates-v1'
        if head_initialization is None:
            head_initialization = 'independent-uniform-legal-support-v1' if flat else 'random-heads-v1'
        if head_initialization not in ('independent-uniform-legal-support-v1', 'random-heads-v1'):
            raise ValueError('Unknown parallel head initialization')
        if not flat and head_initialization != 'random-heads-v1':
            raise ValueError('Uniform complete-candidate initialization requires the flat contract')
        config = config or UnifiedV3Config(recursive_encoder='gated', spatial_grid_size=10,
            attribute_encoding='typed', spatial_pooling='weighted', frontend_sharing='shared')
        if (config.recursive_encoder, config.spatial_grid_size, config.attribute_encoding,
                config.spatial_pooling, config.frontend_sharing) != ('gated', 10, 'typed', 'weighted', 'shared'):
            raise ValueError('Parallel policy requires the shared typed weighted 10x10 backbone')
        super().__init__(config)
        self.probability_contract = probability_contract
        self.head_initialization = head_initialization
        self.wait_quantity_encoding=wait_quantity_encoding
        self.row_projection = mlp(config.width + 1, config.width)
        choice_head = FlatChoiceHead if probability_contract=='flat-candidates-uniform-coordinates-v1' else ParallelChoiceHead
        self.choice_head = choice_head(config.width)
        self.quantity_head = ParallelQuantityHead(config.width,encoding=wait_quantity_encoding)
        if flat:self.backbone.shared_encoder.fp32_forward=True
        if head_initialization == 'independent-uniform-legal-support-v1':
            # Only the final learned scoring maps start at zero. Hidden/key
            # features retain their random initialization, so the output maps
            # receive gradients immediately and upstream layers after an update.
            # In dot-product heads, zero ONE side, never both query and key.
            for output in (self.choice_head.row[-1], self.quantity_head.query[-1],
                           self.quantity_head.bias, self.position_head.query[-1],
                           self.position_head.bias, self.position_head.offset_x[-1],
                           self.position_head.offset_y[-1]):
                nn.init.zeros_(output.weight)
                if output.bias is not None:
                    nn.init.zeros_(output.bias)
        if flat:
            # Keep all hidden projections BF16 under autocast. The seven
            # terminal score projections use the FP32 master parameters.
            for layers in (self.choice_head.row,self.quantity_head.query,self.position_head.query,
                           self.position_head.offset_x,self.position_head.offset_y):
                layers[-1]=PolicyScoreLinear(layers[-1])
            self.quantity_head.bias=PolicyScoreLinear(self.quantity_head.bias)
            self.position_head.bias=PolicyScoreLinear(self.position_head.bias)
        self.replay_batch_limit = 32 if probability_contract == 'flat-candidates-uniform-coordinates-v1' else 64
        self.replay_token_budget = 128000

    @staticmethod
    def sample_indices(logits, *, sizes=None, selected=None, greedy=False, generators=None):
        if selected is not None or greedy or generators is None:
            return UnifiedV3Policy.sample_indices(logits, sizes=sizes, selected=selected,
                                                  greedy=greedy, generators=generators)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        distribution = torch.distributions.Categorical(logits=logits, validate_args=False)
        probabilities = distribution.probs
        selections = []; start = 0
        while start < len(generators):
            stop = start + 1
            generator = generators[start]
            width = probabilities.shape[1] if sizes is None else sizes[start]
            # Spatial candidates belonging to an episode are consecutive.
            # One draw for their matrix avoids a CUDA launch per candidate,
            # while each episode still owns its independent RNG stream.
            while (generator is not None and stop < len(generators)
                   and generators[stop] is generator
                   and (sizes is None or sizes[stop] == width)):
                stop += 1
            if stop == start + 1:
                values = probabilities[start, :sizes[start]] if sizes is not None else probabilities[start]
                indices = torch.multinomial(values, 1, generator=generator)
            else:
                # Group only equal supports. A different episode's padded
                # width must not change this episode's random stream, and
                # smaller sizes must still exclude unmasked trailing logits.
                values = probabilities[start:stop, :width]
                indices = torch.multinomial(values, 1, generator=generator).squeeze(-1)
            selections.append(indices); start = stop
        indices = torch.cat(selections)
        return indices, distribution.log_prob(indices), distribution.entropy()

    def input_tensor(self, key, values, dtype=None):
        # A cached inference tensor cannot be saved for a later backward pass.
        # Index/mask constants also belong to their device and requested dtype.
        key = (key, dtype, str(self.device), torch.is_inference_mode_enabled())
        cache = getattr(self, '_input_tensors', None)
        if cache is not None and key in cache:
            self._input_hits += 1
            return cache[key]
        values = values() if callable(values) else values
        return super().input_tensor(key, values, dtype)

    def _rows(self, observations):
        key = ('parallel-rows', tuple(id(o) for o in observations))
        cache = getattr(self, '_input_metadata', None)
        if cache is not None and key in cache:
            self._metadata_hits += 1
            return key, cache[key]
        leaves = []; tokens = []; token_rows = []; sizes = []; owners = []; local = []
        groups = []; qrows = []; prows = []; signatures = []; maps = []
        for batch, observation in enumerate(observations):
            if observation.get('protocol') != PROTOCOL or observation['phase'] not in ('draft', 'battle'):
                raise ValueError('Invalid parallel observation')
            if observation['typed_entities']['registry_hash'] != registry_manifest()['sha256']:
                raise ValueError('Entity registry mismatch')
            legal = observation['legal_actions']
            if not legal:
                raise ValueError('Controllable observation has no legal action')
            sizes.append(len(legal)); lookup = {}
            for j, leaf in enumerate(legal):
                identity = signature(leaf)
                if identity in lookup:
                    raise ValueError('Duplicate complete action signature')
                if not identity or identity[0][0] != 'operation':
                    raise ValueError('Action signature must start with operation')
                row = len(leaves); lookup[identity] = row; signatures.append(identity)
                leaves.append(leaf); owners.append(batch); local.append(j)
                groups.append(batch * len(OPERATIONS) + OPERATIONS.index(identity[0][1]))
                token_rows.extend([row] * len(leaf['choices'])); tokens.extend(leaf['choices'])
                if type(leaf['maximum']) is not int or leaf['maximum'] < 1:
                    raise ValueError('Empty quantity range')
                if leaf['field_active']['quantity']:
                    if identity[0][1] == 'wait':
                        durations=leaf.get('execution',{}).get('wait_durations')
                        if self.wait_quantity_encoding==LINEAR_WAIT:
                            if leaf['maximum']>2048:raise ValueError('Wait quantity exceeds 2048 native ticks')
                            if durations is not None:raise ValueError('Linear wait quantities cannot use indexed wait_durations')
                        elif leaf['maximum']>9:
                            raise ValueError('Parallel wait uses the nine 8-tick doubling candidates')
                        elif durations is not None and durations!=[8*2**i for i in range(leaf['maximum'])]:
                            raise ValueError('Indexed wait durations do not match checkpoint encoding')
                    qrows.append(row)
                if leaf['field_active']['position']:
                    if not tile_mask(leaf['position_mask']).any():
                        raise ValueError('Empty spatial support')
                    prows.append(row)
            maps.append(lookup)
        count = len(leaves); n = max(sizes)
        arrays = dict(owners=np.asarray(owners, np.int64), local=np.asarray(local, np.int64),
            groups=np.asarray(groups, np.int64), token_rows=np.asarray(token_rows, np.int64),
            qrows=np.asarray(qrows, np.int64), prows=np.asarray(prows, np.int64))
        arrays['dest'] = arrays['owners'] * n + arrays['local']
        arrays['group_counts'] = np.bincount(arrays['groups'], minlength=len(observations)*len(OPERATIONS))
        arrays['token_counts'] = np.bincount(arrays['token_rows'], minlength=count)
        arrays['fields'] = np.asarray([FIELDS.index(t['field']) for t in tokens], np.int64)
        if self.config.candidate_identity_residual:
            arrays['identity_tokens']=np.flatnonzero(np.isin(arrays['fields'],[FIELDS.index(f) for f in ('resource','equipment','pet','hero')]))
            arrays['identity_lengths']=np.bincount(arrays['token_rows'][arrays['identity_tokens']],minlength=count)
        arrays['maximum'] = np.asarray([leaves[i]['maximum'] for i in qrows], np.int64)
        arrays['waits'] = np.asarray([signatures[i][0][1] == 'wait' for i in qrows], bool)
        arrays['valid'] = np.arange(n)[None] < np.asarray(sizes)[:, None]
        extras=[]
        for field,lookup in (('operation',{v:i for i,v in enumerate(OPERATIONS)}),
                              ('source',{'army':0,'donated':1}),('mode',{0:0,1:1})):
            ids=np.asarray([i for i,t in enumerate(tokens) if t['field']==field],np.int64)
            arrays[field+'-rows']=ids
            arrays[field+'-values']=np.asarray([lookup[tokens[i]['value']] for i in ids],np.int64)
            extras.append(field)
        # Quantity value embeddings are identical for equal (maximum, unit).
        # Reuse them within this forward graph; never cache learned features
        # across an optimizer step.
        quantity_types=list(dict.fromkeys(zip(arrays['maximum'].tolist(),arrays['waits'].tolist())))
        quantity_lookup={value:i for i,value in enumerate(quantity_types)}
        arrays['quantity_types']=np.asarray([quantity_lookup[v] for v in zip(arrays['maximum'].tolist(),arrays['waits'].tolist())],np.int64)
        arrays['quantity_type_maximum']=np.asarray([v[0] for v in quantity_types],np.int64)
        arrays['quantity_type_waits']=np.asarray([v[1] for v in quantity_types],bool)
        if prows:
            powners=arrays['owners'][arrays['prows']]
            pobs,powners=np.unique(powners,return_inverse=True)
            psizes=np.bincount(powners,minlength=len(pobs));pn=int(psizes.max())
            plocal=np.arange(len(prows))-np.repeat(np.cumsum(psizes)-psizes,psizes)
            arrays['position_observations']=pobs
            arrays['position_owners']=powners
            arrays['position_dest']=powners*pn+plocal
            arrays['first_cells']=np.asarray([int(np.flatnonzero(tile_mask(leaves[i]['position_mask']))[0]) for i in prows],np.int64)
        else:pn=0
        value = dict(leaves=leaves, tokens=tokens, signatures=signatures, maps=maps,
            sizes=sizes, max_rows=n, arrays=arrays, observations=observations,
            max_spatial_rows=pn,extras=extras)
        # The observations already belong to the replay batch. Count new
        # metadata and references, not serialized copies of all entity graphs.
        size = sum(a.nbytes for a in arrays.values()) + count*128 + len(tokens)*32
        if self.wait_quantity_encoding==LINEAR_WAIT and qrows:
            from .parallel_quantity_scores import build_quantity_layout
            layout=build_quantity_layout(arrays['maximum'],arrays['waits'])
            value['quantity_layout']=layout
            size+=sum(a.nbytes for a in layout.values() if isinstance(a,np.ndarray))+32*len(layout['groups'])
        if cache is not None and self._metadata_bytes + size <= 32*1024**2:
            cache[key] = value; self._metadata_bytes += size
        return key, value

    def _token_features(self, encoded, rows, tensor):
        extra = torch.zeros_like(encoded)
        for field,embedding in (('operation',self.operations),('source',self.sources),('mode',self.modes)):
            if len(rows['arrays'][field+'-rows']):
                extra=extra.index_copy(0,tensor(field+'-rows'),embedding(tensor(field+'-values')))
        return self.prefix_norm(encoded + self.fields(tensor('fields')) + extra)

    def parallel_predictions(self, observations):
        """All three business heads predict before any action field is sampled."""
        key, rows = self._rows(observations)
        arrays = rows['arrays']; b = len(observations); n = rows['max_rows']; d = self.config.width
        def tensor(name, dtype=torch.long):
            return self.input_tensor((key, name, dtype), arrays[name], dtype)
        memory, valid, encoded = self.backbone.forward_with_candidates(observations, [t['node'] for t in rows['tokens']])
        candidate_objects=encoded
        encoded = self._token_features(encoded, rows, tensor)
        counts = tensor('token_counts', encoded.dtype)
        contexts = encoded.new_zeros((len(rows['leaves']), d)).index_add(0, tensor('token_rows'), encoded)
        contexts = self.row_projection(torch.cat((contexts/counts.sqrt()[:, None], counts.log1p()[:, None]), -1))
        contexts = contexts + self.query[0,0]
        dest = tensor('dest')
        padded = contexts.new_zeros((b*n, d)).index_copy(0, dest, contexts).reshape(b,n,d)
        # No causal mask and no sampled-prefix tokens: all complete candidate
        # queries read the scene and one another in this single decoder call.
        decoded = self.decoder(padded, memory, tgt_key_padding_mask=~tensor('valid', torch.bool),
                               memory_key_padding_mask=~valid)
        contexts = decoded.reshape(b*n,d).index_select(0,dest)
        if self.config.candidate_identity_residual:
            contexts=self.backbone.fuse_candidate_contexts(contexts,candidate_objects,tensor)
        choice = self.choice_head(contexts, tensor('groups'), tensor('group_counts', contexts.dtype), dest, b, n)
        choice = choice.new_full((b*n,), -torch.inf).index_copy(0,dest,choice).reshape(b,n)
        qrows = tensor('qrows'); quantity = None
        if len(qrows):
            query = self.quantity_head.query(contexts.index_select(0,qrows))
            if self.wait_quantity_encoding==LINEAR_WAIT:
                from .parallel_quantity_scores import parallel_quantity_logits
                layout=rows['quantity_layout']
                def quantity_tensor(name,dtype):
                    return self.input_tensor((key,'quantity-layout',name,dtype),layout[name],dtype)
                quantity=parallel_quantity_logits(self.quantity_head,query,layout,quantity_tensor)
            else:
                maximum = tensor('maximum')
                max_count = int(arrays['maximum'].max())
                values = torch.arange(1,max_count+1,device=self.device)[None].expand(len(qrows),-1)
                type_values=torch.arange(1,max_count+1,device=self.device)[None].expand(len(arrays['quantity_type_maximum']),-1)
                unique_keys=self.quantity_head.embeddings(type_values,tensor('quantity_type_maximum')[:,None],
                    tensor('quantity_type_waits',torch.bool)[:,None])
                keys=unique_keys.index_select(0,tensor('quantity_types'))
                quantity = (keys.float()*query.float()[:,None]).sum(-1)/math.sqrt(d)
                quantity = quantity + self.quantity_head.bias(keys).float().squeeze(-1)
                quantity = quantity.masked_fill(values>maximum[:,None],-torch.inf)
        prows = tensor('prows'); position = None; features = None; position_reference = None
        if len(prows):
            features=self.coarse_position_features(memory,valid,tensor('position_observations'))
            spatial_keys = self.position_head.key(features)
            bias = self.position_head.bias(features).float().squeeze(-1)
            pb=len(arrays['position_observations']);pn=rows['max_spatial_rows'];pdest=tensor('position_dest')
            query = self.position_head.query(contexts.index_select(0,prows))
            query = query.new_zeros((pb*pn,d)).index_copy(0,pdest,query).reshape(pb,pn,d)
            # Explicit casts alone do not bypass autocast: bmm would cast
            # these FP32 inputs back to BF16 before producing policy logits.
            with torch.autocast(self.device.type,enabled=False):
                scores = torch.bmm(query.float(),spatial_keys.float().transpose(1,2))/math.sqrt(d)+bias[:,None]
            position = scores.reshape(pb*pn,2500).index_select(0,pdest)
            mask = self.input_tensor((key,'cell-mask'),lambda:np.stack([
                tile_mask(rows['leaves'][i]['position_mask']).reshape(-1) for i in arrays['prows']]),torch.bool)
            if self.probability_contract == 'flat-candidates-uniform-coordinates-v1':
                support = self.input_metadata((key, 'cell-support'), lambda: np.stack([
                    coordinate_support(rows['leaves'][i]['position_mask']) for i in arrays['prows']]))
                prior = self.input_tensor((key, 'cell-log-support'),
                    lambda: np.log(np.maximum(support, 1)), torch.float32)
                position_reference = self.input_tensor((key, 'cell-log-reference'),
                    lambda: support_log_reference(support), torch.float32)
                position = position + prior
            position = position.masked_fill(~mask,-torch.inf)
        return dict(key=key,rows=rows,memory=memory,contexts=contexts,choice=choice,
                    quantity=quantity,position=position,features=features,
                    position_log_reference=position_reference)

    def coarse_position_features(self,memory,valid,owners):
        """Position queries never read sampled choices or quantities."""
        d=self.config.width
        if not self.config.spatial_branch:
            cells=self.backbone.entity_encoder.tensor(('direct-position-cells',),lambda:np.arange(2500),torch.long)
            xy=self.backbone.entity_encoder.constant(('direct-position-xy',memory.dtype),lambda:
                torch.stack(((cells%50).to(memory.dtype)+.5,(cells//50).to(memory.dtype)+.5),-1)/50)
            queries=self.position_head.coordinates(xy)
            scene=memory.index_select(0,owners);mask=~valid.index_select(0,owners);features=[]
            for start in range(0,len(cells),self.config.position_chunk):
                query=queries[start:start+self.config.position_chunk][None].expand(len(owners),-1,-1)
                attended,_=self.position_head.local_attention(query,scene,scene,key_padding_mask=mask,need_weights=False)
                features.append(self.position_head.local_norm(query+attended))
            return torch.cat(features,1)
        from .v3_set_encoder import sinusoidal
        cells=self.backbone.entity_encoder.tensor(('parallel-grid-cells',),lambda:np.arange(2500),torch.long)
        regions=self.backbone.entity_encoder.tensor(('parallel-grid-regions',),
            lambda:(np.arange(2500)//50//5)*10+(np.arange(2500)%50//5),torch.long)
        features=memory.index_select(0,owners).index_select(1,regions)
        position=self.backbone.entity_encoder.constant(('parallel-grid-pos',features.dtype,d),lambda:
            torch.cat((sinusoidal((cells%50).to(features.dtype),d//2),
                       sinusoidal((cells//50).to(features.dtype),d//2)),-1))
        return features+position[None]

    def _position_predictions(self, predictions, actions, replay_rows, greedy, generators):
        """Complete position refinement for ALL spatial candidates, not chosen ones.

        Replay supplies the recorded coordinates only for their matching row.
        Other rows use a deterministic legal coordinate and never enter loss.
        """
        rows=predictions['rows']; arrays=rows['arrays']; prows=arrays['prows']; key=predictions['key']
        device=self.device; count=len(prows)
        if not count:
            empty=torch.empty(0,dtype=torch.long,device=device)
            return empty,empty,empty,empty.float(),empty.float()
        owners=arrays['owners'][prows]
        gens=None if generators is None else [generators[i] for i in owners]
        logits=predictions['position']
        if actions is not None:
            selected=arrays['first_cells'].tolist()
            for j,(row,owner) in enumerate(zip(prows,owners)):
                if replay_rows[owner]==row:selected[j]=actions[owner]['position']['cell']
        else:selected=None
        cells,lp,ent=self.sample_indices(logits,selected=selected,greedy=greedy,generators=gens)
        flat = self.probability_contract == 'flat-candidates-uniform-coordinates-v1'
        if flat:
            ent = position_exploration(logits, ent, predictions['position_log_reference'])
        cell_values=selected if selected is not None else cells.detach().cpu().tolist()
        pi=torch.as_tensor(prows,device=device);oi=self.input_tensor((key,'position_owners',torch.long),arrays['position_owners'],torch.long)
        local=predictions['features'][oi,cells]
        ctx=self.position_head.offset_context(torch.cat((predictions['contexts'].index_select(0,pi),local),-1))
        coordinate_key=(key,tuple(cell_values))
        masks=self.input_metadata(('parallel-x-masks',coordinate_key),lambda:np.stack([
            offset_masks(rows['leaves'][row]['position_mask'],int(cell)) for row,cell in zip(prows,cell_values)]))
        xlogits=self.position_head.offset_x(ctx).float().masked_fill(~self.input_tensor(('parallel-x-masks',coordinate_key),masks,torch.bool),-torch.inf)
        if flat:
            support = self.input_metadata(('parallel-x-support', coordinate_key), lambda: np.stack([
                coordinate_support(rows['leaves'][row]['position_mask'], cell)
                for row, cell in zip(prows, cell_values)]))
            xlogits = xlogits + self.input_tensor(('parallel-x-log-support', coordinate_key),
                lambda: np.log(np.maximum(support, 1)), torch.float32)
            x_reference = self.input_tensor(('parallel-x-log-reference', coordinate_key),
                lambda: support_log_reference(support), torch.float32)
        selected=masks.argmax(-1).tolist() if actions is not None else None
        if selected is not None:
            for j,(row,owner) in enumerate(zip(prows,owners)):
                if replay_rows[owner]==row:selected[j]=actions[owner]['position']['offset_x']
        x,p,e=self.sample_indices(xlogits,selected=selected,greedy=greedy,generators=gens)
        if flat:
            e = position_exploration(xlogits, e, x_reference)
        lp=lp+p;ent=ent+e
        x_values=selected if selected is not None else x.detach().cpu().tolist()
        ykey=(coordinate_key,tuple(x_values))
        masks=self.input_metadata(('parallel-y-masks',ykey),lambda:np.stack([
            offset_masks(rows['leaves'][row]['position_mask'],int(cell),int(xx))
            for row,cell,xx in zip(prows,cell_values,x_values)]))
        ylogits=self.position_head.offset_y(torch.cat((ctx,self.position_head.x_embedding(x)),-1)).float()
        ylogits=ylogits.masked_fill(~self.input_tensor(('parallel-y-masks',ykey),masks,torch.bool),-torch.inf)
        selected=masks.argmax(-1).tolist() if actions is not None else None
        if selected is not None:
            for j,(row,owner) in enumerate(zip(prows,owners)):
                if replay_rows[owner]==row:selected[j]=actions[owner]['position']['offset_y']
        y,p,e=self.sample_indices(ylogits,selected=selected,greedy=greedy,generators=gens)
        if flat:
            y_reference = self.input_tensor(('parallel-y-log-reference', ykey),
                lambda: support_log_reference(masks), torch.float32)
            e = position_exploration(ylogits, e, y_reference)
        return cells,x,y,lp+p,ent+e

    def _batch_once(self,observations,actions=None,*,greedy=False,generators=None):
        if actions is not None:
            for observation,action in zip(observations,actions):
                if action.get('position_encoding')!=ENCODING:raise ValueError('Parallel policy requires explicit tile50 encoding')
                resolve(observation,action)
        predictions=self.parallel_predictions(observations)
        rows=predictions['rows']; arrays=rows['arrays']; b=len(observations)
        replay_rows=None if actions is None else [lookup[signature(a)] for lookup,a in zip(rows['maps'],actions)]
        # Position never reads the chosen row or count. Its internal refinement
        # is completed before the action's choice is drawn.
        cells,x,y,position_lp,position_ent=self._position_predictions(predictions,actions,replay_rows,greedy,generators)
        selected=None if actions is None else [int(arrays['local'][r]) for r in replay_rows]
        choice,lp,ent=self.sample_indices(predictions['choice'],sizes=rows['sizes'],selected=selected,greedy=greedy,generators=generators)
        offsets=np.cumsum(rows['sizes'])-np.asarray(rows['sizes'])
        chosen=choice+torch.as_tensor(offsets,device=self.device)
        chosen_cpu=replay_rows if replay_rows is not None else chosen.detach().cpu().tolist()
        qmap={int(row):j for j,row in enumerate(arrays['qrows'])}
        active=[i for i,row in enumerate(chosen_cpu) if row in qmap]
        counts=torch.ones(b,dtype=torch.long,device=self.device)
        if active:
            ai=torch.tensor(active,device=self.device)
            qi=torch.tensor([qmap[chosen_cpu[i]] for i in active],device=self.device)
            sizes=[rows['leaves'][chosen_cpu[i]]['maximum'] for i in active]
            selected=None if actions is None else [actions[i]['quantity']-1 for i in active]
            count,p,e=self.sample_indices(predictions['quantity'].index_select(0,qi),sizes=sizes,
                selected=selected,greedy=greedy,generators=None if generators is None else [generators[i] for i in active])
            counts=counts.index_copy(0,ai,count+1);lp=lp.index_add(0,ai,p);ent=ent.index_add(0,ai,e)
        pmap={int(row):j for j,row in enumerate(arrays['prows'])}
        active=[i for i,row in enumerate(chosen_cpu) if row in pmap]
        positions=torch.zeros((b,3),dtype=torch.long,device=self.device)
        if active:
            ai=torch.tensor(active,device=self.device);pi=torch.tensor([pmap[chosen_cpu[i]] for i in active],device=self.device)
            positions=positions.index_copy(0,ai,torch.stack((cells,x,y),-1).index_select(0,pi))
            lp=lp.index_add(0,ai,position_lp.index_select(0,pi));ent=ent.index_add(0,ai,position_ent.index_select(0,pi))
        if actions is not None:return None,lp,ent
        export=torch.cat((counts[:,None],positions,lp[:,None]),-1).detach().cpu().tolist();result=[]
        for observation,row,values in zip(observations,chosen_cpu,export):
            leaf=rows['leaves'][row]
            action=dict(protocol=PROTOCOL,position_encoding=ENCODING,
                choices=[dict(field=t['field'],value=t['value']) for t in leaf['choices']],
                quantity=int(values[0]),position=dict(cell=int(values[1]),offset_x=int(values[2]),offset_y=int(values[3])),
                field_active=dict(leaf['field_active']))
            resolve(observation,action)
            result.append((action,values[4],0.,None))
        return result,lp,ent

    def _batch(self,observations,actions=None,*,greedy=False,generators=None):
        if not observations or (actions is not None and len(actions)!=len(observations)):
            raise ValueError('Empty/misaligned batch')
        if generators is not None and len(generators)!=len(observations):
            raise ValueError('One generator per episode required')
        results=[];probabilities=[];entropies=[]
        for start,stop in self.batch_slices(observations,training=actions is not None):
            result,lp,ent=self._batch_once(observations[start:stop],None if actions is None else actions[start:stop],
                greedy=greedy,generators=None if generators is None else generators[start:stop])
            if result is not None:results.extend(result)
            probabilities.append(lp);entropies.append(ent)
        return None if actions is not None else results,torch.cat(probabilities),torch.cat(entropies)

    def _single(self,obs,action=None,*,greedy=False,generator=None):
        result,lp,ent=self._batch([obs],None if action is None else [action],greedy=greedy,
            generators=None if generator is None else [generator])
        return (action if action is not None else result[0][0]),lp[0],ent[0],None

    def checkpoint_manifest(self):
        result=super().checkpoint_manifest()
        result.update(network_version='set-spatial-v3-parallel',
            action_factorization='P(signature|state)*P(quantity|state,signature)*P(position|state,signature)',
            candidate_decoder='one noncausal full-signature decoder pass before sampling',
            choice_normalization='operation softmax times within-operation signature softmax',
            position_refinement='cell then x then y within each candidate; no sampled choice/count input',
            wait_quantity_encoding=self.wait_quantity_encoding)
        if self.probability_contract=='flat-candidates-uniform-coordinates-v1':
            result.update(network_version='set-spatial-v3-parallel-flat',
                probability_contract=self.probability_contract,
                choice_normalization='single softmax over all complete legal signatures',
                choice_reference='uniform over complete legal signatures; operation/source/group mass follows signature count',
                position_reference='uniform over legal native512 coordinates; cell/x/y logits include legal descendant log-count priors',
                position_exploration='sum of local -KL(p || legal-coordinate-factor-reference) along the selected path',
                choice_exploration='categorical entropy over complete legal signatures; gradient equivalent to negative KL to uniform reference',
                quantity_exploration='categorical entropy over legal quantities; gradient equivalent to negative KL to uniform reference')
        if self.head_initialization == 'independent-uniform-legal-support-v1':
            result.update(head_initialization=self.head_initialization)
        if not self.config.spatial_branch:
            result['network_version']='entity-v3-parallel-flat' if self.probability_contract=='flat-candidates-uniform-coordinates-v1' else 'entity-v3-parallel'
        return result
