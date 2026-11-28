"""Own pre-battle configuration, independent of fixed versus chosen armies.

Native hero modes default to 0 when absent. Health commodities are kept as
raw, bounded log features; they are not interpreted as current combat HP.
Runtime HP/readiness remain in the existing entity and action observations.
"""
import math
from functools import lru_cache

SCHEMA = 'coc-configuration-v3-entity-properties'

CAPACITIES = ('army_housing', 'spell_housing', 'hero_slots', 'own_siege_count',
              'reinforcement_housing', 'reinforcement_siege_count', 'reinforcement_spell_housing')
GLOBAL_FIELDS = (*CAPACITIES, 'townhall_level', 'castle_level', 'fixed_inventory',
                 'lineup_size', 'explicit_source')
ITEM_FIELDS = ('hero_mode', 'hero_mode_known', 'hero_mode_explicit', 'has_alt_mode',
               'hero_state', 'hero_state_known', 'hero_health_override', 'hero_health_known',
               'lineup_position', 'in_lineup', 'equipment_slot', 'equipment_slot_known',
               'selected', 'selected_known', 'available_count', 'available_count_known')
GLOBAL_SIZE = len(GLOBAL_FIELDS)
ITEM_SIZE = len(ITEM_FIELDS)

# Stable semantic keys. Additional properties use another row/key, not another
# network dimension. Every row carries its subject, optional related type,
# four normalized values and four known flags; no native object IDs.
ATTRIBUTE_KEYS = {name:i+1 for i,name in enumerate((
    'capacity_granted','capacity_remaining','draft_pending_equipment','draft_pending_mode',
    'hero_mode_choice','hero_equipment_choice','public_direction','public_object_modes',
    'unit_combat','unit_targeting','spell_effect','equipment_effect','battle_rules',
    'hero_configuration','selection_progress','unit_stats_0','unit_stats_1','unit_stats_2',
    'unit_stats_3','unit_stats_4','unit_stats_5','spell_stats_0','spell_stats_1','spell_stats_2',
    'spell_stats_3','public_weapon','hero_runtime','battle_progress',
    'spell_history','ability_history','unload_history','building_identity','building_configuration','building_weapon',
    *('building_base_'+str(i) for i in range(10)),*('building_alt_'+str(i) for i in range(3)),
    *('building_weapon_stats_'+str(i) for i in range(10)),
    'building_mini_stats','building_mini_extra','building_direction'))}

UNIT_STATS = (('Hitpoints','DPS','AttackRange','Speed'),
              ('AttackSpeed','DamageRadius','HousingSpace','MinAttackRange'),
              ('AirTargets','GroundTargets','IsFlying','HasAltMode'),
              ('AltAirTargets','AltGroundTargets','AltModeFlying','IsJumper'),
              ('AltDPS','AltAttackRange','MultiTargets','ChainAttackDamageReductionPercent'),
              ('PreferedTargetDamageMod','Heal','HealRadius','Damage'))
SPELL_STATS = (('Radius','Damage','NumberOfHits','TimeBetweenHitsMS'),
               ('DamageBoostPercent','SpeedBoost','FreezeTimeMS','InvisibilityTime'),
               ('DuplicateHousing','DuplicateLifetime','HousingSpace','DeployTimeMS'),
               ('ShieldTime','ShieldProtectionPercent','PoisonDPS','DurationMS'))


@lru_cache(32768)
def nominal_attributes(ident, level, donated=False):
    from original_data_catalog import record, level_value
    family=ident//1000000
    table={4:'characters',26:'spells',28:'heroes'}.get(family)
    if table is None:return ()
    meta=record(table,ident);groups=SPELL_STATS if family==26 else UNIT_STATS
    result=[]
    for i,fields in enumerate(groups):
        values=[]
        for field in fields:
            raw=level_value(meta,level-1,field,'')
            if raw in ('TRUE','FALSE'):values.append(float(raw=='TRUE'))
            else:
                try:
                    value=float(raw)
                    values.append(math.copysign(math.log1p(abs(value))/math.log1p(10000),value) if math.isfinite(value) else None)
                except (TypeError,ValueError):values.append(None)
        if any(v is not None for v in values):
            result.append(attribute(('spell_stats_' if family==26 else 'unit_stats_')+str(i),values,
                subject=ident,related=1000014 if donated else 1000006))
    return tuple(result)


def attribute(name, values, *, subject=0, related=0, known=None, source='own-configuration'):
    from .spatial import type_index
    ident=ATTRIBUTE_KEYS[name]
    if len(values)>4:raise ValueError('Attribute rows support four scalar values')
    known=([v is not None for v in values] if known is None else known)
    values=[float(v or 0) for v in values]+[0.]*(4-len(values))
    known=[float(k) for k in known]+[0.]*(4-len(known))
    bits=[float((ident>>i)&1) for i in range(8)]
    return dict(type_id=subject,type_index=type_index(subject),context_type_index=type_index(related),
                kind='configuration',source=source,attribute=name,
                features=bits[:4]+values+known,
                configuration_features=bits+values+known,configuration_attribute=True)


def capacity_attributes(profile, used=None):
    used=used or {}
    scales=(400,20,4,4,100,4,20)
    result=[]
    for i,(key,scale) in enumerate(zip(CAPACITIES,scales)):
        maximum=profile['capacities'][key]
        result.append(attribute('capacity_granted',[i/8,maximum/scale]))
        result.append(attribute('capacity_remaining',[i/8,(maximum-used.get(key,0))/scale]))
    return result


def selected_capacity_usage(items):
    used={key:0 for key in CAPACITIES}
    for item in items:
        kind=item['kind'];source=item['source'];count=item.get('selected',0)
        if kind not in ('troop','spell','hero','siege'):continue
        donated=source=='donated'
        key=('reinforcement_spell_housing' if donated else 'spell_housing') if kind=='spell' else (
            ('reinforcement_siege_count' if donated else 'own_siege_count') if kind=='siege' else
            'hero_slots' if kind=='hero' else 'reinforcement_housing' if donated else 'army_housing')
        used[key]+=count if kind in ('hero','siege') else count*item['features'][5]*50
    return used


def configuration(scenario, profile):
    avatar = scenario.get('attacker', {})
    lineup = avatar.get('home_village_hero_line_up', [h['data'] for h in scenario.get('heroes', [])])
    divisors = (400, 20, 4, 4, 100, 4, 20)
    global_features = [profile['capacities'][k] / d for k, d in zip(CAPACITIES, divisors)]
    global_features += [profile['townhall_level']/20, profile['castle_level']/20,
                        float(profile['task']=='fixed_inventory'), len(lineup)/4,
                        float(profile['source']=='explicit')]
    rows = lambda field: {r['id']: r['cnt'] for r in avatar.get(field, [])}
    slots = avatar.get('character_item_equipped_slots', [])
    return dict(schema_version=SCHEMA, global_fields=GLOBAL_FIELDS,
                item_fields=ITEM_FIELDS, features=global_features, lineup=lineup,
                modes=rows('hero_modes'), states=rows('hero_states'), health=rows('hero_health'),
                slots=dict(zip(slots[::2], slots[1::2])))


def item_features(item, config, option, *, has_alt_mode=False, battle=True):
    ident = item['type_id']; hero = item['kind']=='hero'
    known = hero and battle
    mode = config['modes'].get(ident, 0) if known else 0
    state = config['states'].get(ident, 0) if known else 0
    health = config['health'].get(ident, 0) if known else 0
    lineup = config['lineup'] if battle else []
    slot = config['slots'].get(ident)
    count = option.get('available_count')
    return [float(mode), float(known), float(known and ident in config['modes']), float(has_alt_mode),
            state/4, float(known and ident in config['states']), math.log1p(health)/math.log1p(2**31-1),
            float(known and ident in config['health']), (lineup.index(ident)+1)/4 if ident in lineup else 0.,
            float(ident in lineup), (slot+1)/4 if slot is not None and battle else 0.,
            float(slot is not None and battle), item.get('selected', 0)/400, float(battle),
            (count or 0)/400, float(count is not None)]
