"""Uniform public building properties; native libg still selects combat modes.

Base and alternate catalog values are separate, not guessed effective stats.
Instance configuration includes gear-up and home/war flags with known masks.
Property sets are shared by equal configurations, then bound to entity indices.
"""
import math
from functools import lru_cache
from original_data_catalog import record, level_value, catalog
from .attack_configuration import attribute as _attribute


def attribute(*args,**kwargs):
    return _attribute(*args,source='public-building',**kwargs)

BASE_FIELDS=(
    ('Hitpoints','DPS','Damage','AttackSpeed'),
    ('AttackRange','MinAttackRange','AirTargets','GroundTargets'),
    ('MultiTargets','NumMultiTargets','DamageRadius','BurstCount'),
    ('BurstDelay','PrepareSpeed','CoolDownOverride','TargetingConeAngle'),
    ('DPSLv2','DPSLv3','ProjectileBounces','ChainShootingDistance'),
    ('ChainAttackDistance','ChainAttackDepth','ChainAttackFactor','ChainAttackDamageReductionPercent'),
    ('DieDamage','DieDamageRadius','DieDamageDelay','DamagePermilHp'),
    ('Pushback','PushbackTime','StatusEffectTime','ShockwavePushStrength'),
    ('Damage2','Damage2Radius','Damage2Delay','Damage2Min'),
    ('DefenceTroopCount','DefenceTroopLevel','ActivateAfterSeconds','ActivateCombatOnDamageTaken'),
)
ALT_FIELDS=(
    ('AltDPS','AltAttackSpeed','AltAttackRange','AltCoolDownOverride'),
    ('AltAirTargets','AltGroundTargets','AltMultiTargets','AltNumMultiTargets'),
    ('AltBurstCount','AltBurstDelay','AltAttackMode','AlternatePickNewTargetDelay'),
)


def normalized(raw):
    if raw in ('TRUE','FALSE'):return float(raw=='TRUE')
    try:
        value=float(raw)
        return math.copysign(math.log1p(abs(value))/math.log1p(10000),value) if math.isfinite(value) else None
    except (TypeError,ValueError):return None


@lru_cache(16384)
def properties(ident, level, gear=None, mode=None, war_mode=None, mini=None, weapon=None, angle=None):
    meta=record('buildings',ident);index=max(0,level-1)
    result=[attribute('building_identity',[level/100,float(bool(level_value(meta,index,'GearUpBuilding'))),
        float(level_value(meta,index,'AltAttackMode','FALSE')=='TRUE'),float(level<=0)],subject=ident),
        attribute('building_configuration',[gear,mode,war_mode,mini/20 if mini is not None else None],subject=ident),
        attribute('building_weapon',[weapon/20 if weapon is not None else None],subject=ident)]
    if angle is not None:
        radians=math.radians(angle)
        result.append(attribute('building_direction',[math.sin(radians),math.cos(radians)],subject=ident))
    for prefix,groups in (('building_base_',BASE_FIELDS),('building_alt_',ALT_FIELDS)):
        for i,fields in enumerate(groups):
            values=[normalized(level_value(meta,index,key,'')) for key in fields]
            if any(v is not None for v in values):result.append(attribute(prefix+str(i),values,subject=ident))
    reference='' if level_value(meta,index,'HousesGuardians','FALSE')=='TRUE' else level_value(meta,index,'Weapon')
    weapon_index=max(0,(weapon or 1)-1)
    # Spell Tower wp_lvl chooses a weapon mode, not a weapon upgrade level.
    if level_value(meta,index,'UnlockWeaponMode') and weapon is not None:
        reference=level_value(meta,weapon_index,'UnlockWeaponMode')
    if reference:
        component=next((m for m in catalog('weapons').values() if m['name']==reference),None)
        if component:
            selected=index if level_value(component,0,'CopyOwnerUpgradeLevel','FALSE')=='TRUE' else weapon_index
            for i,fields in enumerate(BASE_FIELDS):
                values=[normalized(level_value(component,selected,key,'')) if 0<=selected<len(component['rows']) else None for key in fields]
                if any(v is not None for v in values):result.append(attribute('building_weapon_stats_'+str(i),values,subject=ident))
    mini_name=level_value(meta,index,'MiniLevels')
    if mini_name and mini:
        component=next((m for m in catalog('mini_levels').values() if m['name']==mini_name),None)
        if component:
            # Expose the individual published increments without inventing a
            # replacement formula for native supercharge stacking.
            for i,row in enumerate(component['rows'][:mini]):
                result.append(attribute('building_mini_stats',[i/20,*[normalized(row.get(k,'')) for k in ('Hitpoints','DPS','AltDPS')]],subject=ident))
                result.append(attribute('building_mini_extra',[i/20,*[normalized(row.get(k,'')) for k in ('DPSLv2','DPSLv3','ProjectileSpellDamageBoost')]],subject=ident))
    return tuple(result)


def attach_properties(entities):
    groups={}
    for i,row in enumerate(entities):
        if row['category']!='building':continue
        config=row.get('building_configuration',{})
        key=(row['type_id'],row.get('level') or 0,config.get('gear'),config.get('attack_mode'),
             config.get('attack_mode_war'),config.get('mini_level'),config.get('weapon_level'),config.get('aim_angle'))
        groups.setdefault(key,[]).append(i)
    return [dict(rows=properties(*key),entity_indices=indices) for key,indices in groups.items()]
