"""Fixed-army adapter: public instance state and owner-bound configurations."""
from copy import deepcopy
from functools import lru_cache
import math
from .entity_schema import (SCHEMA, KINDS, ROLES, attr, definition, table_for,
                            registry_manifest, CAPACITY_FIELDS, type_vocabulary)


def node(ident=0, kind='configuration', role='root', attributes=(), children=()):
    from .entity_schema import type_vocabulary
    if kind not in KINDS or role not in ROLES:raise ValueError('Unknown node kind/role')
    if ident and ident not in type_vocabulary():raise ValueError('Unregistered type')
    return dict(type_id=ident,type_index=type_vocabulary().get(ident,0),kind=kind,role=role,
                attributes=list(attributes),configuration=list(children))


@lru_cache(32768)
def public_definition(ident, level):
    """Immutable public definitions, shared by instances and IPC pickle memoization."""
    def convert(d):
        return node(d['type_id'],role=d['role'],attributes=d['attributes'],
                    children=[convert(c) for c in d['configuration']])
    return convert(definition(table_for(ident),ident,level))


def _building_configuration(ident,level,config):
    from original_data_catalog import record,level_value,catalog
    root=dict(public_definition(ident,level))
    guardian=config.get('guardian')
    if guardian is not None:
        root['configuration']=list(root['configuration'])+[dict(public_definition(guardian['type_id'],guardian.get('level')),role='payload')]
    meta=record('buildings',ident);index=max(0,(level or 1)-1)
    weapon=config.get('weapon_level')
    if weapon is not None:
        root['configuration']=[c for c in root['configuration'] if c['role'] not in ('Weapon','UnlockWeaponMode')]
        reference=level_value(meta,weapon-1,'UnlockWeaponMode','') if level_value(meta,index,'UnlockWeaponMode','') else level_value(meta,index,'Weapon','')
        if level_value(meta,index,'HousesGuardians','FALSE')=='TRUE':reference=''
        component=next((m for m in catalog('weapons').values() if m['name']==reference),None)
        if component:
            child_level=level if level_value(component,0,'CopyOwnerUpgradeLevel','FALSE')=='TRUE' else weapon
            child=dict(public_definition(component['id'],child_level),role='Weapon')
            root['configuration'].append(child)
    # Supercharge rows are increments, never presented as invented effective HP/DPS.
    mini=config.get('mini_level')
    if mini:
        reference=level_value(meta,index,'MiniLevels','')
        component=next((m for m in catalog('mini_levels').values() if m['name']==reference),None)
        root['configuration']=[c for c in root['configuration'] if c['role']!='MiniLevels']
        if component:
            for i in range(min(mini,len(component['rows']))):
                child=dict(public_definition(component['id'],i+1),role='MiniLevels')
                root['configuration'].append(child)
    return root


def build_fixed_observation(observer, observation, frame, native, previous_ticks):
    """Consumes only already-filtered public rows plus our compiled configuration."""
    if observation['phase']!='battle':raise ValueError('Typed v1 currently supports fixed-army combat only')
    native=native or {};frame=frame or {};config=observer.attack_configuration
    rows=observation['entities'];items=observation['items']
    selected=[i for i in items if i['kind'] in ('troop','spell','hero','siege') and i.get('selected',0)>0]
    equipment={i['type_id']:i for i in items if i['kind']=='equipment' and i.get('selected')}
    owners=dict(zip(observer.scenario.get('attacker',{}).get('character_item_equipped_characters',[])[::2],
                    observer.scenario.get('attacker',{}).get('character_item_equipped_characters',[])[1::2]))

    def hero_configuration(ident,level):
        root=dict(public_definition(ident,level))
        root['attributes']=list(root['attributes']);root['configuration']=list(root['configuration'])
        root['attributes'] += [attr('hero_mode',config['modes'].get(ident,0),branch='configuration'),
            attr('hero_state',config['states'].get(ident),branch='configuration'),
            attr('hero_health_override',config['health'].get(ident),branch='configuration')]
        root['attributes'].append(attr('lineup_position',config['lineup'].index(ident) if ident in config['lineup'] else None,branch='configuration'))
        for gear_id,hero_id in owners.items():
            if hero_id!=ident or gear_id not in equipment:continue
            child=dict(public_definition(gear_id,equipment[gear_id]['level']),role='equipment')
            root['configuration'].append(child)
        avatar=observer.scenario.get('attacker',{})
        pets=dict(zip(avatar.get('pets',[])[::2],avatar.get('pets',[])[1::2]))
        pet_levels={o['id']:o['cnt']+1 for o in avatar.get('pet_upgrades',[])}
        if ident in pets:
            pet=pets[ident]
            root['configuration'].append(dict(public_definition(pet,pet_levels[pet]),role='payload'))
        return root

    # This is the known initial garrison definition, not fabricated live units.
    payload=[]
    for item in selected:
        if item['source']=='donated' and item['kind']=='troop':
            payload.append(node(item['type_id'],role='payload',
                attributes=[attr('initial_count',item['selected'],branch='configuration'),
                            attr('loaded_count',None)],
                children=[public_definition(item['type_id'],item['level'])]))
    own_siege={item['type_id'] for item in selected if item['kind']=='siege'}

    def state_attributes(row):
        x,y=row['position'];f=row['features']
        hp_status=row.get('hp_status')
        result=[attr('x',x/50,normalized=True),attr('y',y/50,normalized=True),
                attr('level',row.get('level')),attr('hp',row.get('hp'),status=hp_status),attr('max_hp',row.get('max_hp'),status=hp_status),
                attr('hp_fraction',row['hp']/row['max_hp'] if row.get('hp') is not None and row.get('max_hp',0) else None,normalized=True,status=hp_status),
                attr('width',row['footprint'][0]),attr('height',row['footprint'][1]),
                attr('team',category='team:'+({0:'own',1:'enemy'}.get(row.get('team'),'unknown')),
                     status='known' if row.get('team') in (0,1) else 'unknown'),
                attr('velocity_x',f[15] if f[17] else None,normalized=True),
                attr('velocity_y',f[16] if f[17] else None,normalized=True)]
        for key in ('ability_ready','ability_may_become_ready','ability_used'):
            result.append(attr(key,row.get(key),status=None if row['type_id']//1000000==28 else 'not_applicable'))
        for key,value in row.get('building_configuration',{}).items():
            mapped={'aim_angle':None,'attack_mode':'attack_mode','attack_mode_war':'attack_mode_war',
                    'gear':'gear','mini_level':'mini_level','weapon_level':'weapon_level'}.get(key)
            if mapped:result.append(attr(mapped,value,branch='configuration'))
        angle=row.get('aim_angle')
        result += [attr('direction_sin',math.sin(math.radians(angle)) if angle is not None else None,normalized=True),
                   attr('direction_cos',math.cos(math.radians(angle)) if angle is not None else None,normalized=True)]
        from .runtime_observation import runtime_attributes
        return result+runtime_attributes(row)

    entities=[]
    visible={r['reference']:r for r in rows if r.get('reference') is not None}
    for row in rows:
        ident=row['type_id'];kind=row['category'];level=row.get('level')
        if kind=='building':static=_building_configuration(ident,level,row.get('building_configuration',{}))
        elif ident//1000000==28 and row.get('team')==0:static=hero_configuration(ident,level)
        else:static=public_definition(ident,level)
        from .runtime_observation import runtime_children
        children=[static]+runtime_children(row)
        # Resolve association keys only against already filtered visible rows.
        # Target pointers/instance IDs never become numeric neural features;
        # shallow target nodes avoid cycles between mutually attacking units.
        for target in row.get('attack_targets',[]):
            other=visible.get((target['id'],target['data']))
            if other is not None and other.get('runtime_present',True):
                children.append(node(other['type_id'],other['category'],role='attack_target',
                                     attributes=state_attributes(other)+([attr('attack_slot',target['slot'])] if 'slot' in target else [])))
        if ident in own_siege and row.get('team')==0:children+=payload
        entities.append(node(ident,kind,attributes=state_attributes(row),children=children))

    resource_nodes=[];by_key={}
    for item in selected:
        ident=item['type_id'];source=item['source'];level=item['level'];key=(ident,level,source)
        if key in by_key:raise ValueError('Ambiguous resource identity: '+str(key))
        static=hero_configuration(ident,level) if item['kind']=='hero' else public_definition(ident,level)
        attrs=[attr('source',category='source:'+source),attr('level',level),
               attr('initial_count',item['selected']),attr('remaining_count',item.get('remaining'))]
        if item['kind']=='hero':
            attrs.append(attr('deployed',any(c.get('kind')=='hero' and c.get('data')==ident and c.get('result')==0 for c in observer.command_history)))
        # Ready/use flags must also reach skill action decoding, not just the map.
        live=[r for r in rows if r['type_id']==ident and r.get('team')==0 and r['category']=='unit' and not r.get('is_clone')]
        if len(live)==1:
            attrs += [attr(k,live[0].get(k)) for k in ('ability_ready','ability_may_become_ready','ability_used')]
        children=[static]+(payload if item['kind']=='siege' else [])
        resource_nodes.append(node(ident,'resource',attributes=attrs,children=children));by_key[key]=len(resource_nodes)-1

    # A release command operates on the entire known garrison, not its first troop.
    operations=[]
    for action in observation['resources']:
        kind=action['kind']
        if kind=='wait':n=node(kind='resource',attributes=[attr('previous_ticks',action.get('wait_ticks',8))])
        elif kind=='reinforcement':n=node(kind='resource',children=payload)
        else:
            key=(action['type_id'],action.get('level'),action.get('source','army'))
            if key not in by_key:raise ValueError('Action has no selected resource: '+str(key))
            n=resource_nodes[by_key[key]]
        operations.append(n)

    attrs=[attr('elapsed_seconds',frame.get('step',0)*.016),attr('destruction',frame.get('destruction',0)),
           attr('remaining_seconds',native.get('battle_remaining_seconds')),attr('stars',native.get('stars')),
           attr('ended',bool(frame.get('ended',False))),attr('phase',category='phase:battle'),
           attr('previous_ticks',previous_ticks),attr('is_start',observer.last_action is None)]
    profile=observer.context['attack_options']
    attrs += [attr('attacker_townhall',profile['townhall_level'],branch='static'),
              attr('defender_townhall',observer.context['target']['townhall_level'],branch='static'),
              attr('castle_level',profile['castle_level'],branch='static'),
              attr('max_steps',observer.scenario.get('max_steps',16000),branch='static'),
              (attr('battle_mode',5,branch='static') if observer.scenario.get('battle_mode')=='clan_war' else attr('battle_mode',category='battle_mode:direct',branch='static'))]
    attrs += [attr(key,observer.context['attack_options']['capacities'][key[len('capacity_'):]],branch='static') for key in CAPACITY_FIELDS]
    last=observer.last_action
    if last:
        attrs.append(attr('previous_kind',category='operation:'+last['kind']))
        cell=last.get('cell')
        if cell is not None:
            dx=last.get('offset_x',128)/256 if observer.native_positions else .5
            dy=last.get('offset_y',128)/256 if observer.native_positions else .5
            attrs += [attr('previous_x',((cell%observer.position_size)+dx)/observer.position_size,normalized=True),
                      attr('previous_y',((cell//observer.position_size)+dy)/observer.position_size,normalized=True)]
        from .spatial import COUNTS
        attrs.append(attr('previous_count',0 if last['kind']=='wait' else COUNTS[last.get('count_index',0)] if last['kind']=='troop' else 1))
        commands=getattr(observer,'last_decision_commands',[])
        attrs += [attr('previous_success_count',sum(c.get('result')==0 for c in commands)),
                  attr('previous_rejected_count',sum(c.get('result')!=0 for c in commands))]
    # Known defender knowledge belongs to context, never our deployable resources.
    castle=observer.context['target']['reinforcements']
    attrs.append(attr('completeness',category='completeness:'+('complete' if castle['knowledge']=='scouted' else 'unknown')))
    enemy=[]
    if last and last.get('previous_type_id'):
        previous_type=last['previous_type_id']
        # The release command uses a UI marker ID, not a deployable troop type.
        if previous_type in type_vocabulary():
            enemy.append(node(previous_type,kind='context',attributes=[
                attr('previous_kind',category='operation:'+last['kind']),
                attr('level',last.get('previous_level')),
                attr('source',category='source:'+last.get('previous_source','unknown'))]))
    for item in castle['units'] or []:
        enemy.append(node(item['type_id'],attributes=[attr('level',item.get('level')),attr('scouted_count',item.get('count'))]))
    enemy.append(node(1000014,attributes=[attr('capacity_reinforcement_housing',castle['potential_capacity']['troop_housing'],branch='static')]))
    return dict(schema=SCHEMA,registry_hash=registry_manifest()['sha256'],entities=entities,
                resources=resource_nodes,operations=operations,context=node(kind='context',attributes=attrs,children=enemy),
                coverage=dict(exact_cooldowns=False,exact_buff_timers=False,attack_targets=True,
                              runtime_status_version='native-runtime-v1',spell_remaining_ms=True,clone_lifetime_ticks=True,
                              special_ability_runtime=True,health_reduction_timers=True,triggered_trap_memory=True,
                              runtime_effect_semantics='native objects; unverified categories rejected'))


def validate_observation(payload,entity_count,operation_count):
    if payload['schema']!=SCHEMA or payload['registry_hash']!=registry_manifest()['sha256']:
        raise ValueError('Typed observation registry/schema mismatch')
    if len(payload['entities'])!=entity_count or len(payload['operations'])!=operation_count:
        raise ValueError('Typed instance/action alignment mismatch')
