"""Typed draft state for the entity-set policy; no hidden combat state."""
import math
from .entity_observation import node, public_definition, _building_configuration
from .entity_schema import attr, CAPACITY_FIELDS, registry_manifest

SCHEMA = 'coc-entity-set-draft-v2'


def build_draft_observation(builder, observation):
    """Build from the exact legal draft snapshot, including equipment ownership.

    Dynamic resource and action lists belong to each snapshot. Immutable draft
    world nodes and catalog definition trees are shared within the builder.
    Action list order exactly follows observation['resources'].
    """
    entities = getattr(builder, '_entity_set_world', None)
    if entities is None:
        entities = []
        for row in observation['entities']:
            ident, kind, level = row['type_id'], row['category'], row.get('level')
            x, y = row['position']
            if kind in ('building','obstacle'):
                x += row['footprint'][0]/2
                y += row['footprint'][1]/2
            config = (_building_configuration(ident, level, row.get('building_configuration', {}))
                      if kind == 'building' else public_definition(ident, level))
            attributes = [attr('x', x/50, normalized=True), attr('y', y/50, normalized=True),
                          attr('width', row['footprint'][0]), attr('height', row['footprint'][1]),
                          attr('level', level), attr('hp', row.get('hp')),
                          attr('max_hp', row.get('max_hp')),
                          attr('team', category='team:'+{0:'own',1:'enemy'}.get(row.get('team'),'unknown'),
                               status='known' if row.get('team') in (0,1) else 'unknown')]
            for key,value in row.get('building_configuration',{}).items():
                if key in ('attack_mode','attack_mode_war','gear','mini_level','weapon_level'):
                    attributes.append(attr(key,value,branch='configuration'))
            angle=row.get('aim_angle')
            attributes += [attr('direction_sin', math.sin(math.radians(angle)) if angle is not None else None, normalized=True),
                           attr('direction_cos', math.cos(math.radians(angle)) if angle is not None else None, normalized=True)]
            entities.append(node(ident, kind, attributes=attributes, children=[config]))
        builder._entity_set_world = entities

    resources = []
    lookup = {}
    for item in observation['items']:
        if item['source'] not in ('army','donated'):
            continue
        ident, level, source = item['type_id'], item.get('level'), item['source']
        key = (ident, source)
        if key in lookup:
            raise ValueError('Ambiguous draft resource identity: '+str(key))
        attrs = [attr('level', level), attr('source', category='source:'+source),
                 attr('selected', item.get('selected', 0))]
        group = ('pets' if item['kind']=='pet' else 'equipment' if item['kind']=='equipment' else 'reinforcements' if source=='donated'
                 else 'heroes' if item['kind']=='hero' else 'spells' if item['kind']=='spell' else 'army')
        option = next((v for v in builder.profile.get(group, []) if v['type_id']==ident), {})
        attrs.append(attr('available_count', 1 if group=='pets' else option.get('available_count')))
        if group!='equipment':
            attrs.append(attr('stock_limit',category='stock:'+('unbounded' if option.get('available_count') is None and group!='pets' else 'finite')))
        children = [public_definition(ident, level)]
        if item['kind']=='hero':
            attrs.append(attr('hero_mode', builder.modes.get(ident), branch='configuration'))
            for gear in builder.gear.get(ident, []):
                gear_item = next(i for i in observation['items'] if i['type_id']==gear and i['kind']=='equipment')
                children.append(dict(public_definition(gear, gear_item['level']), role='equipment'))
            pet = builder.pets.get(ident)
            if pet is not None:
                pet_item = next(i for i in observation['items'] if i['type_id']==pet and i['kind']=='pet')
                children.append(dict(public_definition(pet, pet_item['level']), role='payload'))
        lookup[key] = len(resources)
        resources.append(node(ident, 'resource', attributes=attrs, children=children))

    operations = []
    for operation in observation['resources']:
        group = operation['draft_group']
        if group == 'finish':
            operations.append(node(kind='resource'))
            continue
        if group == 'pet_skip':
            hero = resources[lookup[(operation['hero_type_id'], 'army')]]
            operations.append(node(kind='resource',children=[dict(hero, role='root')]))
            continue
        ident = operation['type_id']
        source = 'donated' if group == 'reinforcements' else 'army'
        index = lookup[(ident, source)]
        base = resources[index]
        children = list(base['configuration'])
        attrs = list(base['attributes'])
        if group in ('equipment', 'hero_mode', 'pets'):
            owner = operation['hero_type_id']
            hero = resources[lookup[(owner, 'army')]]
            children.append(dict(hero, role='root'))
        if group == 'hero_mode':
            attrs.append(attr('selected_mode', operation['hero_mode']))
        operations.append(node(ident, 'resource', attributes=attrs, children=children))

    attrs = [attr('phase', category='phase:draft'),
             attr('attacker_townhall', builder.profile['townhall_level'], branch='static'),
             attr('defender_townhall', builder.observer.context['target']['townhall_level'], branch='static'),
             attr('castle_level', builder.profile['castle_level'], branch='static')]
    for key in CAPACITY_FIELDS:
        name = key[len('capacity_'):]
        attrs.extend((attr(key, builder.profile['capacities'][name], branch='static'),
                      attr(key, builder.profile['capacities'][name]-builder.used[name], branch='dynamic')))
    castle=builder.observer.context['target']['reinforcements']
    attrs.append(attr('completeness', category='completeness:'+('complete' if castle['knowledge']=='scouted' else 'unknown')))
    known_defenders=[node(item['type_id'], attributes=[attr('level',item.get('level')),attr('scouted_count',item.get('count'))])
                     for item in castle['units'] or []]
    known_defenders.append(node(1000014,attributes=[attr('capacity_reinforcement_housing',castle['potential_capacity']['troop_housing'],branch='static')]))
    return dict(schema=SCHEMA, registry_hash=registry_manifest()['sha256'], entities=entities,
                resources=resources, operations=operations, context=node(kind='context', attributes=attrs, children=known_defenders))


def current_battle_observation(payload):
    """Strip previous-action metadata for the current-state-only set policy.

    Do not mutate the legacy payload, which may still be used by old policies.
    WAIT operation length is an action parameter and remains in its node.
    """
    excluded = {'previous_ticks', 'is_start', 'previous_kind', 'previous_x',
                'previous_y', 'previous_count', 'previous_result',
                'previous_success_count', 'previous_rejected_count', 'previous_age'}
    context = dict(payload['context'])
    context['attributes'] = [a for a in context['attributes'] if a['key'] not in excluded]
    context['configuration'] = [child for child in context['configuration']
        if not any(a['key']=='previous_kind' for a in child['attributes'])]
    entities=[]
    for entity in payload['entities']:
        if entity['kind'] not in ('building','obstacle'):
            entities.append(entity)
            continue
        attributes=list(entity['attributes'])
        by_key={a['key']:a for a in attributes}
        for axis,size in (('x','width'),('y','height')):
            position=by_key.get(axis);extent=by_key.get(size)
            if position and extent and position['status']=='known' and extent['status']=='known':
                center=position['value']+float(extent['raw_value'])/100
                replacement=dict(position,value=center,raw_value=center)
                attributes[attributes.index(position)]=replacement
        entities.append(dict(entity,attributes=attributes))
    return dict(payload, schema='coc-entity-set-battle-v2', context=context, entities=entities)
