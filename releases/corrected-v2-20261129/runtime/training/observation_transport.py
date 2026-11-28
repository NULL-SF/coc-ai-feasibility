"""Immutable numeric entity inputs shared by acting, IPC and gradient replay."""
import numpy as np
from coc_battle.spatial import ENTITY_SIZE

def prepare_entity_set_draft(observation,world_cache):
    """Freeze draft input once, sharing its immutable terrain across decisions."""
    payload=observation.get('typed_entities',{})
    if payload.get('schema')!='coc-entity-set-draft-v2' or payload.get('numeric_nodes'):
        return observation
    from .typed_entity_tensorizer import freeze_draft_payload
    dynamic=freeze_draft_payload(payload,world_cache)
    result=dict(observation,typed_entities=dynamic)
    for key in ('grid','channels','entities','entity_arrays','items','global','attack_configuration','configuration_attributes','entity_properties'):
        result.pop(key,None)
    return result

def entity_directions(rows):
    """Public degree orientation, with an explicit known flag."""
    return np.asarray([[np.sin(np.deg2rad(float(r["aim_angle"]))), np.cos(np.deg2rad(float(r["aim_angle"]))),1.] if r.get("aim_angle") is not None else [0.,0.,0.] for r in rows],dtype=np.float32).reshape(len(rows),3)

def entity_arrays(rows):
    n=len(rows)
    return dict(directions=entity_directions(rows),types=np.asarray([r['type_index'] for r in rows],dtype=np.int64),
        ids=np.asarray([r['type_id'] for r in rows],dtype=np.int64),
        levels=np.asarray([r['level'] if r.get('level') is not None else -1 for r in rows],dtype=np.int32),
        positions=np.asarray([r['position'] for r in rows],dtype=np.float32).reshape(n,2),
        features=np.asarray([r['features'] for r in rows],dtype=np.float32).reshape(n,ENTITY_SIZE))

def inference_observation(observation):
    if ('entity_arrays' in observation or ('entities' not in observation and observation.get('typed_entities',{}).get('schema')=='coc-entity-set-battle-v2')) and ('typed_entities' not in observation or observation['typed_entities'].get('numeric_nodes') in (1,2,3,4)):return observation
    result=dict(observation)
    entity_set=result.get('typed_entities',{}).get('schema')=='coc-entity-set-battle-v2'
    if entity_set:result.pop('entities',None)
    elif 'entity_arrays' not in result:result['entity_arrays']=entity_arrays(result.pop('entities'))
    if 'typed_entities' in result:
        from .typed_entity_tensorizer import numeric_payload,flat_payload
        result['typed_entities']=flat_payload(numeric_payload(result['typed_entities']))
        if result['typed_entities'].get('schema')=='coc-entity-set-battle-v2':
            # The entity-set policy consumes typed nodes and action masks only.
            # Keep the original full observation in the native worker.
            for key in ('grid','channels','entity_arrays','items','global','attack_configuration','configuration_attributes','entity_properties'):
                result.pop(key,None)
    return result


class EpisodeObservationTransport:
    """Reuse the exact actor input for replay; scoped to one immutable episode."""
    def __init__(self):
        self.prepared={}

    def prepare(self,observation):
        payload=inference_observation(observation)
        self.prepared[id(observation)]=(observation,payload)
        return payload

    def prepare_direct_delta(self,observation,encoder):
        payload=dict(observation)
        if 'entity_arrays' not in payload:payload['entity_arrays']=entity_arrays(payload.pop('entities'))
        packet=encoder.encode(payload['typed_entities'])
        snapshot=encoder.decoder.decode(packet)
        self.prepared[id(observation)]=(observation,dict(payload,typed_entities=snapshot))
        return dict(payload,typed_entities=packet)

    def consume(self,observation):
        entry=self.prepared.pop(id(observation),None)
        if entry is not None:
            assert entry[0] is observation
            return entry[1]
        return inference_observation(observation)

    def clear(self):
        self.prepared.clear()


def compact_typed_inference(payload):
    """Drop legacy duplicates only at the typed actor IPC boundary.

    Complete replay observations and typed attributes remain untouched.
    Caller must exclude legacy and tactical-context policies.
    """
    if 'typed_entities' not in payload:raise ValueError('Compact transport requires typed input')
    result={k:v for k,v in payload.items() if k not in
            ('configuration_attributes','entity_properties','attack_configuration','items','global')}
    result['entity_arrays']={k:payload['entity_arrays'][k] for k in ('types','positions')}
    return result
