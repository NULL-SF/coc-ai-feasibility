"""Nominal public catalog properties; unknown levels never get guessed statistics."""
from functools import lru_cache
import math
from coc_battle.spatial import _meta
from original_data_catalog import level_value

NUMERIC=('Hitpoints','DPS','AltDPS','AttackRange','AltAttackRange','MinAttackRange','AttackSpeed','AltAttackSpeed',
         'DamageRadius','Speed','Damage','Radius','FreezeTimeMS','DamageBoostPercent','BuildingDamageBoostPercent','PoisonDPS',
         'HousingSpace','NumberOfHits','DeployTimeMS','DurationMS')
BOOLEAN=('AirTargets','GroundTargets','AltAirTargets','AltGroundTargets','IsFlying','IsJumper','MultiTargets')
FEATURE_SIZE=2*(len(NUMERIC)+len(BOOLEAN))

@lru_cache(65536)
def public_combat_features(ident,level):
    meta=_meta(ident)
    if meta is None or level is None or level<1 or level>len(meta['rows']):return (0.,)*FEATURE_SIZE
    features=[]
    for field in NUMERIC:
        raw=level_value(meta,level-1,field,'')
        try:value=float(raw);known=math.isfinite(value)
        except (TypeError,ValueError):value=0.;known=False
        features.extend((math.copysign(math.log1p(abs(value))/math.log1p(10000),value) if known else 0.,float(known)))
    for field in BOOLEAN:
        raw=str(level_value(meta,level-1,field,'')).upper()
        features.extend((float(raw in ('TRUE','1')),float(raw in ('TRUE','FALSE','0','1'))))
    return tuple(features)
