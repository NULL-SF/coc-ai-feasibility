"""Versioned actor protocol. Masks and execution share the same prefix tree.

References are association keys, never numeric neural features. A legal leaf is
one action signature, not a pre-enumerated army. One complete battle action is queued into one normal original tick.
Feedback is exposed only after that tick; wait advances its selected tick count.
"""
import hashlib
import json
import numpy as np
from .entity_observation import node

PROTOCOL='coc-unified-attack-v3'
OPERATIONS=('add_troop','add_spell','add_siege','select_hero','set_equipment','set_pet',
            'set_hero_mode','start_attack','deploy_troop','cast_spell','deploy_hero',
            'deploy_siege','deploy_reinforcements','activate_hero_ability','unload_siege',
            'redeploy_recalled','wait')
FIELDS=('operation','source','resource','equipment','pet','hero','mode','group')
NATIVE_KINDS=dict(deploy_troop='troop',cast_spell='spell',deploy_hero='hero',deploy_siege='siege',
                  deploy_reinforcements='reinforcement',activate_hero_ability='ability',
                  unload_siege='unload',redeploy_recalled='recall',set_hero_mode='hero_mode')


def token(field,value,representation=None):
    return dict(field=field,value=value,node=representation or node(kind='resource'))


def leaf(operation,fields=(),*,maximum=1,quantity=False,spatial=False,position_mask=None,**execution):
    if type(maximum) is not int or maximum<1:raise ValueError('Empty quantity range')
    result=dict(choices=[token('operation',operation),*fields],maximum=maximum,
                field_active=dict(choice=True,quantity=quantity,position=spatial),execution=execution)
    if spatial:
        mask=np.asarray(position_mask,dtype=bool)
        if mask.ndim!=2 or not mask.any():raise ValueError('Empty spatial support')
        result['position_mask']=mask
    return result


def matching(observation,prefix):
    return [x for x in observation['legal_actions'] if len(x['choices'])>=len(prefix) and
            all(a['field']==b['field'] and a['value']==b['value'] for a,b in zip(x['choices'],prefix))]


def candidates(observation,prefix):
    leaves=matching(observation,prefix);i=len(prefix);result={}
    if not leaves:raise ValueError('Masked action prefix')
    if any(len(x['choices'])==i for x in leaves):
        if not all(len(x['choices'])==i for x in leaves):raise ValueError('Ambiguous action signature')
        return []
    for x in leaves:
        t=x['choices'][i];result.setdefault((t['field'],str(t['value'])),t)
    return list(result.values())


def resolve(observation,action):
    if action.get('protocol')!=PROTOCOL:raise ValueError('Incompatible action protocol')
    found=matching(observation,action.get('choices',[]))
    if len(found)!=1 or len(found[0]['choices'])!=len(action.get('choices',[])):raise ValueError('Incomplete or masked action')
    x=found[0];n=action.get('quantity')
    if type(n) is not int or (x['field_active']['quantity'] and not 1<=n<=x['maximum']):raise ValueError('Masked quantity')
    if x['field_active']['position']:
        from .v3_positions import LEGACY, legal
        p=action.get('position',{});cell=p.get('cell');dx=p.get('offset_x');dy=p.get('offset_y');mask=x['position_mask']
        if not legal(mask,p,action.get('position_encoding',LEGACY)):raise ValueError('Masked position')
    if action.get('field_active')!=x['field_active']:raise ValueError('Action signature mismatch')
    return x


def command(observation,action):
    x=resolve(observation,action);op=x['choices'][0]['value']
    if op=='wait':return []
    a=dict(x['execution']);a['kind']=NATIVE_KINDS[op];a.setdefault('data',0)
    if x['field_active']['position']:
        from .v3_positions import LEGACY, raw_coordinates
        xx,yy=raw_coordinates(action['position'],action.get('position_encoding',LEGACY))
        a.update(x=xx/512,y=yy/512)
    return [dict(a) for _ in range(action['quantity'] if x['field_active']['quantity'] else 1)]


def clean_execution(commands):
    return [{k:v for k,v in x.items() if k!='resource_key'} for x in commands]


def manifest():
    value=dict(deployment_exclusion='first_successful_flag_or_siege',hero_mode_switch='until_hero_deployment',protocol=PROTOCOL,operations=OPERATIONS,fields=FIELDS,tick_unit=1,
               coordinates='half_tile_100x100_plus_256_native_offsets',
               battle_sequence='one_action_per_decision_normal_native_tick_then_feedback',
               action_ticks=1,wait_ticks='quantity',quantity_scope='same_resource_same_position',
               reward='2*stars+destruction/100',advantage='group_population_std_floor_1e-6')
    value['sha256']=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    return value
