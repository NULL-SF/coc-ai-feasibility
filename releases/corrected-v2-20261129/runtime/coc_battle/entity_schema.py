"""Versioned, typed fixed-army observations. No native combat rules live here."""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

SCHEMA = 'coc-fixed-army-entities-v1'
ENCODING = 'typed-entities-v1'
KINDS = ('building', 'unit', 'effect', 'trap', 'obstacle', 'resource', 'context', 'configuration')
SOURCES = ('unknown', 'army', 'donated', 'defender', 'summoned', 'cloned')
STATES = ('known', 'unknown', 'not_applicable')
BRANCHES = ('static', 'configuration', 'dynamic')
TABLES = ('buildings', 'characters', 'heroes', 'spells', 'character_items', 'weapons',
          'special_abilities', 'pets', 'traps', 'projectiles', 'obstacles', 'mini_levels', 'guardians')

# Append-only names. Published catalog units remain explicit (not guessed SI units).
# Presentation, economy and account progression fields are intentionally excluded.
CATALOG_FIELDS = tuple(dict.fromkeys('''Hitpoints HitPoints DPS Damage AttackSpeed CoolDownOverride
AttackRange MinAttackRange Speed HousingSpace Width Height AirTargets GroundTargets IsFlying
IsJumper HasAltMode AltModeFlying AltAttackMode AltDPS AltAttackRange AltAttackSpeed AltCoolDownOverride
AltAirTargets AltGroundTargets AltMultiTargets AltNumMultiTargets MultiTargets NumMultiTargets
DamageRadius BurstCount BurstDelay AltBurstCount AltBurstDelay PrepareSpeed TargetingConeAngle
DPSLv2 DPSLv3 ProjectileBounces ChainShootingDistance ChainAttackDistance ChainAttackDepth
ChainAttackFactor ChainAttackDamageReductionPercent BounceDamageReductionPercent MaxBounceDistance
DieDamage DieDamageRadius DieDamageDelay DieDamageAffectsAir DamagePermilHp Damage2 Damage2Radius
Damage2Delay Damage2Min Pushback PushbackTime PushbackSpeed PushbackHousingLimit PushbackAfterHit
StatusEffectTime ShockwavePushStrength DefenceTroopCount DefenceTroopLevel ActivateAfterSeconds
ActivateCombatOnDamageTaken AlternatePickNewTargetDelay Radius NumberOfHits TimeBetweenHitsMS
DeployTimeMS ChargingTimeMS HitTimeMS DurationMS FreezeTimeMS FreezeOuterTimeMS FreezePercent
InvisibilityTime DuplicateHousing DuplicateLifetime DamageBoostPercent BuildingDamageBoostPercent
SpeedBoost ShieldTime ShieldProtectionPercent PoisonDPS Heal HealRadius HealOnActivation
ImmuneToHealing ImmunitySiegeMachines ImmunityWalls TriggersTraps CanAttackWhileMoving
AttackCount PreferedTargetDamageMod PreferredTargetDamageMod RetargetAfterHit RetargetRadius
RetargetTimer NewTargetAttackDelay PickNewTargetAfterPushback TargetHighestHousing
TargetableByGroundAndAir TargetingImmunityTotems MaxActivations DeactivateAfterNumberOfHits
SummonTroopCount SummonLevel SummonCooldown SummonDelay SummonTime SummonLimit SummonLifetimeLimit
SpawnAmounts NumSpawns SpawnLvl SpawnUpgradeLevel SpawnDuration SpawnInitialDelayMs TimeBetweenSpawnsMs
SpawnOnAttack SpawnWhenDamaged SpawnIdle DontSpawnSecondaryWhenEjected InheritHealthPercentage
UseHealthToHeal UseHealthToHealPercentModifier HealthRecoveryPercent ExtraHealthMax ExtraHealthMin
ExtraHealthPermil AmmoCount AmmoCost ExecuteHealthPermil DamageMultiplierTarget
FrostOnHitTime FrostOnHitPercent JumpHeightPercentage TargetGroupsRadius TargetGroupsRange
TargetGroupsMinWeight FriendlyGroupWeight EnemyGroupWeight AlertRadius HealerWeight
MaxSearchRadiusForDefender LeashLength SpawnDelay CantBeEjected ResourcePer100Hours ResourceMax
ProjectileSpellDamageBoost BuildingDamageBoost HealthBoost SpeedBoostPercentage DamageBoostPercentage
AttackSpeedPercentage ActiveAfterBattleBegin ActiveAfterPlaceCommand ActiveAfterPlayerInput
ActiveAfterTakingDamage ActiveAfterTime ActiveAfterTimeTargeting ActiveOnAttackBegin ActiveOnDeath
ActiveWhileAlive ActiveWhileAloneRadius ActiveAfterNumBuildingsDestroyed ActiveAfterNumHits
ActiveOnBecomingTargetable ActiveOnMasterDeath ActiveAfterFriendlyHousingSpaceDied
ActivateAfterNumReceivedHits ActivationCooldown DeactivateAfterTime DeactivateAfterTimeTargeting
DeactivateAfterNumberOfHits DeactivateAfterNumReceivedHits DeactivateOnDeath DeactivateWhenAllSpawnsDone
DeactivateAfterMasterDies PreActivationDelayTime PreDeactivationDelayTime
BoostAttackSpeedPercentage BoostDamagePercentage DisableAttacking DisableRetargeting
DontActivateWhenDead DontHealDuringPreactivateDelay ExtraDamageFlat ExtraDamagePercentageAgainstTarget
HeroDamageMultiplier ImmuneToFriendlySpells IncreasingDamage IsInvisible Untargetable
IgnoreObstacles MaxActivations PercentHealthIncrease TroopCount TroopLevel SpawnnedTroopsPerDamage
SpawnnedTroopsPerHit SpawnRemainingTroopsOnDeath CopySpawnnedTroopLevelFromAvatar SpawnDelayBetweenHitsMS
GiveAbilityToCharacter GiveAbilityToMaster GiveAbilityToSpawnedTroop GivenAbilityTargetsOwner
ReflectCooldownMS ReflectedDamage ReflectedRange ReflectsDamage Regeneration RegenerationTimeBetweenHitsMS
SelfDamagePerHit SelfDestruct StunOnHitTime StunTargetOnActivateTime TrapShieldProtectionPercent
RecallHealPercent RecallHousing RecallSpeedBoost RecallSpeedBoostTimeMS RecallTroopsRadius
ActAsPenetratingDamage ActAsPenetratingRadius ActAsPenetratingAirTargets ActAsPenetratingGroundTargets
PenetratingExtraRange PenetratingRadius ProjectileOnActivationCount ProjectileOnActivationDifferentTargets
ChainAttackAllowMultipleChains ChainAttackDelay ChainAttackKeepOriginalDamageForInitialHit
MovementOverrideDistance AttachToMaster TargetKilledCooldownTimer
Hidden TriggerRadius CombatActivationDelay Lv2SwitchTime Lv3SwitchTime HousingSpaceAlt HousingSpaceSiege
ShockwaveArcLength ShockwaveExpandRadius AimRotateStep GearUpBuilding GearUpLevelRequirement
DefenderCount SecondaryTroopCnt SecondaryTroopLvl DefenceTroopDynamic SelfAsAoeCenter
IsUnderground WallMovementCost DoesNotOpenCC DamageReductionToStorages DamageMultiplierPercent
MergeSearchRadius AttackMultipleBuildings EvolveTime InheritSpecialAbilities PreferHeroes FightWithGroups
BunkerTroopCount1 BunkerTroopCount2 BunkerDegenerationTime BunkerSpawnDist Damage2FalloffStart Damage2FalloffEnd
LoseHpPerTick LoseHpInterval ForceRetaliation ConsumeDebrisOnSummon DebrisSummonCompletionTime
DiesWhenSpawnLimitReached TargetAlwaysValidDuringAttack SmoothJump JumpHeightPercent
StunTimeMS BoostTimeMS SpeedBoost2 ImmunityTH_CC ImmunityStorages ImmunityTotems JumpBoostMS
ImmunityOtherBuildings TargetingRadius ResurrectHitpointPercentage GuardianDamageMultiplier
PoisonIncreaseSlowly AttackSpeedBoost BoostLinkedToPoison PoisonAffectAir BoostDefenders
TroopDamagePermil BuildingDamagePermil SpawnFirstGroupSize ImmunityHeroes ImmunityOtherCharacters
ImmunityGuardians Overgrowth DoesNotAffectOwner ShrinkReduceSpeedRatio ShrinkHitpointsRatio
PauseCombatComponentsMs ConeAngle MinRadius MinDamage ImmortalTime DestroyWalls NoClipping
MasterAura DebrisProjectileFindNewTarget DebrisCountLimit DebrisProjectileCenter
DebrisProjectileCenterNearestBuilding RandomRadius RandomRadiusAffectsOnlyGfx
SpellsBoostedByParent SimulatePlayerInputOnDeath CreateAoEFromRange DeactivateAfterPlayerInput
TriggerCooldownOnDeactivation ActiveOnExtraPowerLevel ActivationCanOverrideActiveAbility
ProjectileOnActivationCopyTarget DeactivateWhenAnyCriteriaMet GrowthScale HealthOverride
DisableDefaultEquipment ChainAttackFrostOrStunEnabled ProjectileOnActivationCircleOutDistance
NotPausedWhileRecalled ActivateFromGameSystem DeactivateFromGameSystem DeactivateAfterTargetingTimeReset
TurnSpeed FixedTargeting PoisonOnHitDuration DeactivateWhileNotAloneRadius HideDefender
DeactivateAfterNumBuildingsDestroyed ActivateAfterHomeBuildingDies Priority ForceRetargetOnActivation
DeactivateAfterHousingSpaceDeployed MultiHitsTarget HealOnReflect
'''.split()))
REFERENCE_FIELDS = {
    'Weapon': ('weapons', None), 'UnlockWeaponMode': ('weapons', None),
    'Projectile': ('projectiles', None), 'AuraSpell': ('spells', 'AuraSpellLevel'),
    'SpecialAbilities': ('special_abilities', 'SpecialAbilitiesLevel'),
    'MainAbilities': ('special_abilities', 'MainAbilityLevels'),
    'SecondaryAbilities': ('special_abilities', 'SecondaryAbilityLevels'),
    'ExtraAbilities': ('special_abilities', 'ExtraAbilityLevels'),
    'GivenAbility': ('special_abilities', 'GivenAbilityLevel'),
    'CastSpell': ('spells', 'CastSpellLevel'), 'SelfSpell': ('spells', 'SelfSpellLevel'),
    'RageOnHitSpell': ('spells', 'RageOnHitSpellLevel'),
    'PoisonOnHitSpell': ('spells', 'PoisonOnHitSpellLevel'),
    'SpawnedTroop': ('characters', 'TroopLevel'),
    'SummonTroop': ('characters', 'SummonLevel'), 'AbilitySummonTroop': ('characters', 'SummonLevel'),
    'DieDamageSpell': ('spells', None), 'ChainSpell': ('spells', 'ChainSpellLevel'),
    'SpawnedCharAir': ('characters', 'SpawnUpgradeLevel'),
    'SpawnedCharGround': ('characters', 'SpawnUpgradeLevel'),
    'MiniLevels': ('mini_levels', None),
    'AltProjectile': ('projectiles', None), 'PenetratingProjectile': ('projectiles', None),
    'ProjectileOnActivation': ('projectiles', None), 'ActAsPenetratingProjectile': ('projectiles', None),
    'ReflectProjectile': ('projectiles', None), 'TargetedProjectile': ('projectiles', None),
    'DefenceTroopCharacter': ('characters', 'DefenceTroopLevel'),
    'DefenceTroopCharacter2': ('characters', 'DefenceTroopLevel'),
    'SecondaryTroop': ('characters', 'SecondaryTroopLvl'),
    'EvolveToCharacter': ('characters', None), 'MergeToCharacter': ('characters', None),
    'UnitsToSpawn': ('characters', 'SpawnUpgradeLevel'),
    'GiveSpecialAbility': ('special_abilities', 'GivenSpecialAbilityLevel'),
    'HitSpellOverride': ('spells', 'HitSpellLevelOverride'),
}
CATEGORY_FIELDS = ('PreferredTarget', 'PreferredMovementTarget', 'PreferedTargetBuilding',
                   'PreferedTargetBuildingClass', 'SecondaryTargetingClass', 'BuildingClass',
                   'DamageMultiplierTarget','SecondaryTargetBuildingClass','ExtraDamageTarget',
                   'MovementOverrideTarget','CastSpellTarget','ReflectBehavior','SpawnPattern','SummonPattern')
INSTANCE_FIELDS = tuple('''level x y width height hp max_hp hp_fraction team source selected initial_count
remaining_count deployed velocity_x velocity_y motion_known gear attack_mode attack_mode_war mini_level
weapon_level direction_sin direction_cos hero_mode hero_state hero_health_override lineup_position
ability_ready ability_may_become_ready ability_used available_count stock_limit selected_mode
remaining_seconds stars destruction elapsed_seconds previous_ticks ended phase task
previous_kind previous_x previous_y previous_count previous_result previous_success_count
previous_rejected_count previous_age is_start loaded_count completeness freshness
attacker_townhall defender_townhall castle_level max_steps battle_mode scouted_count
runtime_present lifetime_remaining_ticks effect_remaining_ms effect_age_ticks effect_active effect_activation_count effect_cooldown_remaining_ms effect_activation_pending effect_deactivation_pending effect_time_since_activation_ms effect_duration_remaining_ms effect_activation_delay_ms effect_deactivation_delay_ms health_reduction_value effect_remaining_ticks effect_activation_delay_ticks trap_triggered trap_spent attack_slot
'''.split())
CAPACITY_FIELDS = tuple('capacity_' + s for s in (
    'army_housing', 'spell_housing', 'hero_slots', 'own_siege_count', 'reinforcement_housing',
    'reinforcement_siege_count', 'reinforcement_spell_housing'))
KEYS = {name: i + 1 for i, name in enumerate(dict.fromkeys((*CATALOG_FIELDS, *CATEGORY_FIELDS, *REFERENCE_FIELDS,
        *INSTANCE_FIELDS, *CAPACITY_FIELDS)))}
ROLES = ('root', 'equipment', 'weapon_base', 'weapon_alt', *REFERENCE_FIELDS, 'payload', 'attack_target')
REGISTRY_PATH=Path(__file__).with_name('entity_registry_v1.json')
_FROZEN=json.loads(REGISTRY_PATH.read_text())
if set(KEYS)!=set(_FROZEN['keys']) or set(ROLES)!=set(_FROZEN['roles']):
    raise ValueError('Register new attributes/roles explicitly; never renumber existing IDs')
KEYS=_FROZEN['keys']
ROLES=tuple(_FROZEN['roles'])


@lru_cache(None)
def categories():
    return _FROZEN['categories']


def discover_categories():
    """Audit helper only. Registration is explicit; discovery never renumbers IDs."""
    from original_data_catalog import catalog
    values = {'team:unknown', 'team:own', 'team:enemy', 'team:neutral',
              'phase:battle', 'phase:draft', 'task:fixed_inventory', 'task:planner',
              'stock:finite', 'stock:unbounded', 'stock:unknown',
              'completeness:complete', 'completeness:partial', 'completeness:unknown'}
    values.update('source:' + x for x in SOURCES)
    values.update('operation:' + x for x in ('wait','troop','spell','hero','ability','siege','reinforcement','unload'))
    values.add('battle_mode:direct')
    for table in TABLES:
        for meta in catalog(table).values():
            for row in meta['rows']:
                for field in CATEGORY_FIELDS:
                    if row.get(field): values.add(field + ':' + row[field])
                for field in REFERENCE_FIELDS:
                    if row.get(field):values.add(field+':'+row[field])
                for field in CATALOG_FIELDS:
                    raw=row.get(field,'')
                    if not raw or raw in ('TRUE','FALSE'):continue
                    try:[float(x.strip()) for x in raw.split(';') if x.strip()]
                    except ValueError:values.add(field+':'+raw)
    return {v: i + 1 for i, v in enumerate(sorted(values))}


@lru_cache(None)
def registry_manifest():
    body = dict(schema=SCHEMA, keys=KEYS, categories=categories(), roles=ROLES, types=type_vocabulary(),
                numeric='signed-log1p/10000; coordinates/50; fractions unchanged',
                catalog_units='pinned native catalog units; no unverified SI conversion')
    return dict(body, sha256=hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest())


@lru_cache(None)
def type_vocabulary():
    return {int(ident):index for ident,index in _FROZEN['types'].items()}


def attr(key, value=None, *, branch='dynamic', category=None, status=None, normalized=False):
    if key not in KEYS: raise ValueError('Unregistered attribute: ' + key)
    if branch not in BRANCHES: raise ValueError('Unregistered branch')
    status = status or ('unknown' if value is None and category is None else 'known')
    if status not in STATES: raise ValueError('Unregistered status')
    if category is not None:
        if category not in categories(): raise ValueError('Unregistered category: ' + category)
        kind, encoded, raw = 'category', categories()[category], category
    elif isinstance(value, bool): kind, encoded, raw = 'boolean', float(value), value
    elif isinstance(value,(tuple,list)):
        if not 1<=len(value)<=64:raise ValueError('Registered vector capacity exceeded')
        raw=[float(v) for v in value]
        if not all(math.isfinite(v) for v in raw):raise ValueError('Nonfinite vector')
        kind='vector'
        encoded=[v if normalized else math.copysign(math.log1p(abs(v))/math.log1p(10000),v) for v in raw]
    else:
        kind, raw = 'number', value
        if value is None: encoded = 0.
        else:
            value = float(value)
            if not math.isfinite(value): raise ValueError('Nonfinite attribute: ' + key)
            encoded = value if normalized else math.copysign(math.log1p(abs(value))/math.log1p(10000), value)
    return dict(key=key, key_id=KEYS[key], branch=branch, status=status,
                value_type=kind, value=encoded if status=='known' else 0., raw_value=raw)


@lru_cache(32768)
def definition(table, ident, level, depth=0):
    """Immutable-by-convention public definitions; explicit, bounded references."""
    from original_data_catalog import record, level_value, catalog
    meta=record(table, ident)
    result=dict(type_id=ident, kind='configuration', role='root', attributes=[], configuration=[])
    if level is not None and (level < 1 or level > len(meta['rows'])):
        result['attributes']=[attr('level', level, status='unknown', branch='static')]
        return result
    index=level-1 if level is not None else None
    result['attributes'].append(attr('level',level,branch='static'))
    def field_value(key,default=''):
        if index is not None:return level_value(meta,index,key,default)
        # Unknown level does not hide properties proven identical at every level.
        values={level_value(meta,i,key,default) for i in range(len(meta['rows']))}
        return next(iter(values)) if len(values)==1 else None
    base=[];alt=[]
    for key in CATALOG_FIELDS:
        raw=field_value(key)
        if raw is None:
            (alt if key.startswith('Alt') else base).append(attr(key,None,branch='static'))
            continue
        if raw=='':continue
        if raw in ('TRUE','FALSE'): value=raw=='TRUE'
        else:
            try:value=float(raw)
            except ValueError:
                try:value=[float(x.strip()) for x in raw.split(';') if x.strip()]
                except ValueError:
                    row=attr(key,category=key+':'+raw,branch='static')
                    (alt if key.startswith('Alt') else base).append(row)
                    continue
        row=attr(key,value,branch='static')
        (alt if key.startswith('Alt') else base).append(row)
    for key in (k for k in CATEGORY_FIELDS if k not in CATALOG_FIELDS):
        raw=field_value(key)
        if raw:base.append(attr(key,category=key+':'+raw,branch='static'))
    result['attributes']+=base
    if alt:result['configuration'].append(dict(type_id=ident,kind='configuration',role='weapon_alt',attributes=alt,configuration=[]))
    for field,(child_table,level_field) in REFERENCE_FIELDS.items():
        raw=field_value(field)
        if not raw:continue
        result['attributes'].append(attr(field,category=field+':'+raw,branch='static'))
        if depth>=3:continue  # Preserve the explicit reference without recursively expanding cycles.
        if field=='Weapon' and field_value('HousesGuardians','FALSE')=='TRUE':continue
        names=[x.strip() for x in raw.split(';') if x.strip()]
        raw_levels=field_value(level_field) if level_field else ''
        levels=[x.strip() for x in (raw_levels or '').split(';') if x.strip()]
        children={m['name']:m for m in catalog(child_table).values()}
        for n,name in enumerate(names):
            child=children.get(name)
            # A native spawned troop may be a secondary pet (Phoenix Egg).
            if child is None and child_table=='characters':
                child=next((m for m in catalog('pets').values() if m['name']==name),None)
            if child is None:continue  # Unresolved references are reported, never substituted.
            try:child_level=int(levels[n if len(levels)>1 else 0]) if levels else (1 if len(child['rows'])==1 else None)
            except (IndexError,ValueError):child_level=None
            if field=='Weapon':child_level=1
            if child_table=='weapons' and level_value(child,0,'CopyOwnerUpgradeLevel','FALSE')=='TRUE':child_level=level
            resolved_table='pets' if child['id']//1000000==73 else child_table
            nested=dict(definition(resolved_table,child['id'],child_level,depth+1),role=field)
            result['configuration'].append(nested)
    return result


@lru_cache(None)
def table_for(ident):
    from original_data_catalog import catalog
    for table in TABLES:
        if ident in catalog(table):return table
    raise ValueError('Unregistered pinned type: ' + str(ident))
