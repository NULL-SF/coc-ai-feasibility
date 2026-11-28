"""Inspectable policy input from exact scenario data plus native observations.

Variable-length records are returned here; model-side padding and embeddings
are separate. Missing native fields remain None, with explicit availability.
"""
from ._legacy import NATIVE
from original_data_catalog import record, level_value

from native_coordinates import MAP_TILES,RAW_PER_TILE

SCHEMA = 'coc-policy-input-v2-native-extent'


def build_structured_input(scenario, frame=None, *, episode_id=None, visibility=None,
                           phase='battle', attack_options=None, scouting=None):
    if phase == 'draft':
        if visibility not in (None, 'player-observable'):
            raise ValueError('Draft context only exposes player-observable information')
        from .draft_context import build_draft_context
        return build_draft_context(scenario, attack_options, scouting=scouting)
    if phase != 'battle':
        raise ValueError('Expected draft or battle phase')
    visibility = visibility or 'omniscient-debug'
    if visibility != 'omniscient-debug':
        raise ValueError('Player-visible filtering has not been implemented')
    if frame is None:
        raise ValueError('Battle phase requires a native observation frame')
    if attack_options is not None or scouting is not None:
        raise ValueError('Attack options and scouting belong to the draft phase')
    static = []
    for group, table in [('buildings','buildings'),('traps','traps'),('heroFlags','hero_flags'),
                         ('obstacles','obstacles'),('decos','decos')]:
        for obj in scenario['layout'].get(group, []):
            meta = record(table,obj['data']); lvl = obj.get('lvl',0)
            width,height = [int(level_value(meta,max(0,lvl),key,'1')) for key in ('Width','Height')]
            static.append({'entity_id':obj['id'],'type_id':obj['data'],'group':group,
                           'level':lvl+1,'level_source':'scenario_initial',
                           'under_construction':lvl==-1,
                           'position_tiles':[obj['x'],obj['y']], 'footprint_tiles':[width,height],
                           'is_wall':obj['data']==1000010,
                           'ammo':obj.get('ammo'), 'weapon_level':obj['wp_lvl']+1 if 'wp_lvl' in obj and level_value(meta,max(0,lvl),'Weapon') else None,
                           'mini_level':obj['minilvl']+1 if 'minilvl' in obj else None,
                           'attack_mode':obj.get('attack_mode'),'air_mode':obj.get('air_mode'),
                           'aim_angle':obj.get('aim_angle'),
                           'privileged':group=='traps'})
    configured = {(obj['entity_id'],obj['type_id']):obj for obj in static}
    entities = []
    for obj in frame['entities']:
        initial = configured.get((obj['id'],obj['data']))
        hp,max_hp = obj.get('hp_raw'),obj.get('max_hp_raw')
        entities.append({'entity_id':obj['id'],'type_id':obj['data'],'kind':obj['kind'],
                         'native_village':obj['village'],'team':None,
                         'level':initial['level'] if initial else None,
                         'level_source':'scenario_initial' if initial else None,
                         'initial_layout_entity':initial is not None,
                         'position_raw':[obj['x_raw'],obj['y_raw']],
                         'position_normalized':[obj['x_raw']/(RAW_PER_TILE*MAP_TILES),obj['y_raw']/(RAW_PER_TILE*MAP_TILES)],
                         'hp_raw':hp,'max_hp_raw':max_hp,
                         'hp_ratio':hp/max_hp if hp is not None and max_hp and max_hp>0 else None,
                         'hp_component_active':obj.get('hp_component_active'),
                         'availability':{'native_team':False,'native_level':False,
                                         'configured_level':initial is not None,'hp':hp is not None}})
    configured_inventory = []
    for group in ('army','spells','heroes'):
        for item in scenario.get(group,[]):
            configured_inventory.append({'type_id':item['data'],'source':group,'level':item['level'],
                                         'initial_count':item['count'],'native_slot':None})
    for item in scenario.get('attacker',{}).get('alliance_units',[]):
        from donation_levels import donation_level
        configured_inventory.append({'type_id':item['id'],'source':'donated','level':donation_level(item['id'],item['lvl']),
                                     'initial_count':item['cnt'],'native_slot':None})
    inventory = [{'type_id':item['data'],'level':item['level'],'native_count':item['count'],
                  'remaining_count':None if item['data']//1000000==28 else item['count'],
                  'hero_ready':None,'ability_ready':None}
                 for item in frame['inventory']]
    return {'schema_version':SCHEMA,'episode_id':episode_id,'engine_version':'18.647.5',
            'visibility':visibility,
            'global':{'step':frame['step'],'tick_ms':16,'elapsed_seconds':frame['step']*.016,
                      'native_clock':frame['clock'],'native_destruction':frame['destruction'],
                      'ended':frame['ended'],'stars':None,'remaining_seconds':None,
                      'battle_mode':scenario.get('battle_mode','direct'),
                      'attacker_townhall':scenario.get('attacker',{}).get('town_hall_lvl',0)+1,
                      'defender_townhall':next(o['lvl']+1 for o in scenario['layout']['buildings'] if o['data']==1000001)},
            'map':{'construction_bounds_tiles':[3,3,47,47], 'deployment_coordinate_range':[0,MAP_TILES], 'deployment_upper_bound_exclusive':True,
                   'native_position_scale':RAW_PER_TILE,'static_entities':static},
            'entities':entities,'configured_inventory':configured_inventory,'inventory':inventory,
            'defending_hero_levels':[{'type_id':h['id'],'level':h['cnt']+1,
                                      'level_source':scenario.get('layout_source',{}).get('defending_hero_level_sources',{}).get(str(h['id']),'scenario_avatar')}
                                     for h in scenario.get('defender',{}).get('hero_upgrade',[])],
            'availability':{'player_visibility_filter':False,'exact_legal_action_mask':False,
                            'hero_readiness':False,'native_entity_levels':False,
                            'star_semantics':False,'remaining_time_semantics':False},
            'tensor_contract':{'type_id':'categorical embedding; never numeric magnitude',
                               'entity_id':'temporal association only; exclude from learned numeric features',
                               'unknown':'None becomes zero only together with an availability mask',
                               'padding':'variable-length arrays; batch adapter supplies entity/inventory padding masks'}}
