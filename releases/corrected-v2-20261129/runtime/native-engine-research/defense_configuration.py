"""Pinned data constraints for scenario authoring, not replacement game logic.

Reports known bounds separately from unrecovered native legality checks. This
module never labels a configuration fully official-client legal.
"""
import csv
import json
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import random
from engine_runtime import OUT
from original_data_catalog import catalog, record, level_value
from input_validation import integer


@lru_cache(None)
def donation_limits():
    """Read limits queried from whole original functions for the pinned data."""
    path = OUT/'native-donation-limits.json'
    if not path.exists():
        return {}
    manifest = json.loads(path.read_text())
    if manifest.get('apk_version') != '18.647.5' or not manifest.get('castle_argument_verified'):
        raise ValueError('Unverified donation limit manifest')
    return {row['id']:row for row in manifest['units']}


@lru_cache(None)
def spell_donation_limits():
    path = OUT/'native-spell-donation-limits.json'
    if not path.exists():return {}
    manifest=json.loads(path.read_text())
    if manifest.get('apk_version')!='18.647.5' or not manifest.get('castle_argument_verified'):
        raise ValueError('Unverified spell donation limit manifest')
    return {row['id']:row for row in manifest['units']}


@lru_cache(None)
def townhall_limits(townhall):
    integer(townhall, 1, len(catalog('townhall_levels')))
    limits = {}
    with (OUT/'decoded-assets/logic/townhall_levels.csv').open() as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            if index == 0:
                continue
            # This table inherits across named TH records, not just upgrade rows.
            limits.update({k:v for k,v in row.items() if v != ''})
            if int(row['Name']) == townhall:
                return limits
    raise ValueError('Town Hall metadata unavailable')


def max_level(meta, townhall, field='TownHallLevel'):
    levels = [i+1 for i in range(len(meta['rows']))
              if int(level_value(meta, i, field, '0')) <= townhall]
    return max(levels, default=0)


def context(scenario):
    halls = [b for b in scenario['layout']['buildings'] if b['data'] == 1000001]
    if len(halls) != 1:
        raise ValueError('配置必须恰好包含一个主世界大本营')
    return halls[0]['lvl'] + 1


def mode_field_for(meta, group):
    # Native AltAttackMode describes X-Bow, Inferno and Multi Gear Tower.
    # Gear-up alternatives need a separately recovered gear-up state/context;
    # don't enable them just because the shared attack component has a mode.
    if group=='buildings' and level_value(meta,0,'AltAttackMode','FALSE')=='TRUE' and not level_value(meta,0,'GearUpBuilding'):
        return 'attack_mode'
    if group=='traps' and level_value(meta,0,'HasAltMode','FALSE')=='TRUE':
        return 'air_mode'
    return None


def inspect(scenario):
    th = context(scenario)
    limits = townhall_limits(th)
    issues, objects, advisories = [], [], []
    def issue(path, message):
        issues.append({'path':path, 'message':message})
    for group, table in [('buildings','buildings'),('traps','traps')]:
        counts = Counter(o['data'] for o in scenario['layout'].get(group, []))
        for ident, count in counts.items():
            meta = record(table, ident)
            cap = 1 if ident == 1000001 else int(limits.get(meta['name'], '0'))
            if count > cap:
                message=f"{meta['name']} 数量 {count} 超过 {th} 本常规玩家上限 {cap}"
                if scenario.get('layout_source'):advisories.append(message)
                else:issue(group,message)
        for o in scenario['layout'].get(group, []):
            meta = record(table, o['data']);bound = th if o['data']==1000001 else max_level(meta, th)
            path=f"layout.{group}[id={o['id']}]"
            if o['lvl']+1 > bound:
                message=f"{meta['name']} {o['lvl']+1} 级超过 {th} 本常规玩家上限 {bound}"
                if scenario.get('layout_source'):advisories.append(message)
                else:issue(path,message)
            if level_value(meta,o['lvl'],'VillageType','0') != '0':
                issue(path, '主世界配置包含其他村庄对象')
            mode_field=mode_field_for(meta,group)
            for field in ('attack_mode','air_mode'):
                if field not in o: continue
                if type(o[field]) not in (bool,int) or o[field] not in (False,True):
                    issue(path+'.'+field,'模式必须是原版布尔值或历史 0/1 输入')
                elif o[field] and field != mode_field:
                    if scenario.get('layout_source'):advisories.append(meta['name']+' 保留来源替代模式，由原版加载器解释')
                    else:issue(path+'.'+field,'此对象的替代模式未接入合法解锁上下文')
            if 'aim_angle' in o:
                step=int(level_value(meta,o['lvl'],'AimRotateStep','0'))
                angle=o['aim_angle']
                if type(angle) is not int or not step or angle<0 or angle>=360 or angle%step:
                    issue(path+'.aim_angle','朝向不符合原版旋转步长')
            objects.append({'id':o['id'],'data':o['data'],'group':group,'name':meta['name'],
                'level':o['lvl']+1,'max_level':bound,
                'mode_field': mode_field_for(meta,group),
                'aim_step':int(level_value(meta,o['lvl'],'AimRotateStep','0')),
                'max_count':1 if o['data']==1000001 else int(limits.get(meta['name'],'0'))})
            if group=='buildings':
                from full_configuration import mini_level,weapon_name
                weapon=next((m for m in catalog('weapons').values() if m['name']==weapon_name(meta,o['lvl'])),None)
                objects[-1].update(ammo_capacity=int(level_value(meta,max(0,o['lvl']),'AmmoCount','0')),
                    max_weapon_level=len(weapon['rows']) if weapon else 0,
                    max_mini_level=mini_level(meta,o['lvl'],th)+1)
    defender = scenario.get('defender',{})
    if defender.get('town_hall_lvl', th-1) != th-1:
        issue('defender.town_hall_lvl','防守头像本数与地图大本营不一致')
    hero_halls=[o for o in scenario['layout']['buildings'] if o['data']==1000071]
    hall_level=max((o['lvl']+1 for o in hero_halls),default=0)
    hero_levels={h['id']:h['cnt']+1 for h in defender.get('hero_upgrade',[])}
    flags=scenario['layout'].get('heroFlags',[])
    assigned=[f.get('m_defendingHero_0') for f in flags if f.get('m_defendingHero_0') is not None]
    if len(assigned)!=len(set(assigned)):
        if scenario.get('layout_source'):advisories.append('来源阵型在多个旗帜重复配置同一英雄')
        else:issue('layout.heroFlags','同一英雄重复出现在多个防守旗帜')
    heroes=[]
    for ident in sorted(set(hero_levels)|set(assigned)):
        meta=record('heroes',ident)
        maximum=min(max_level(meta,th,'RequiredTownHallLevel'),max_level(meta,hall_level,'RequiredHeroTavernLevel'))
        level=hero_levels.get(ident)
        if level is None:issue('defender.hero_upgrade',f"{meta['name']} 防守旗帜缺少明确等级")
        elif level>maximum:
            message=f"{meta['name']} {level} 级超过当前本数/英雄殿堂常规上限 {maximum}"
            if scenario.get('layout_source'):advisories.append(message)
            else:issue('defender.hero_upgrade',message)
        if level_value(meta,0,'VillageType','0')!='0':issue('defender.hero_upgrade','不能在主世界使用夜世界英雄')
        heroes.append({'data':ident,'name':meta['name'],'level':level,'max_level':maximum})
    castles=[o for o in scenario['layout']['buildings'] if o['data']==1000014]
    cc=castles[0] if len(castles)==1 else None
    capacity=int(level_value(record('buildings',1000014),cc['lvl'],'HousingSpace','0')) if cc else 0
    used=0
    donation_rules=donation_limits()
    for row in defender.get('alliance_units',[]):
        meta=record('characters' if row['id']//1000000==4 else 'spells',row['id'])
        if row['cnt']==0:continue
        if row['id']//1000000!=4:
            issue('defender.alliance_units','防守援军不接受法术条目');continue
        if level_value(meta,row['lvl'],'DisableDonate','FALSE')=='TRUE' or level_value(meta,row['lvl'],'Deprecated','FALSE')=='TRUE' or level_value(meta,0,'VillageType','0')!='0':
            issue('defender.alliance_units',f"{meta['name']} 不能作为常规主世界援军")
        if level_value(meta,0,'ProductionBuilding')=='Siege Workshop':
            issue('defender.alliance_units','攻城器械不是防守城堡单位')
        rule=donation_rules.get(row['id'])
        if not rule:
            issue('defender.alliance_units',f"{meta['name']} 缺少原版援军等级检查证据")
        elif cc:
            maximum=rule['max_level0_by_castle'][cc['lvl']]
            if not rule['can_donate']:
                issue('defender.alliance_units',f"{meta['name']} 未通过原版可捐赠类型检查")
            if not rule['min_level0']<=row['lvl']<=maximum:
                issue('defender.alliance_units',f"{meta['name']} 等级 {row['lvl']+1} 超出 {cc['lvl']+1} 级城堡原版接收范围 {rule['min_level0']+1}..{maximum+1}")
        used+=int(level_value(meta,row['lvl'],'HousingSpace','0'))*row['cnt']
    if used>capacity:issue('defender.alliance_units',f'援军占用 {used}，城堡容量只有 {capacity}')
    if cc:
        for key,expected in [('castle_lvl',cc['lvl']),('castle_total',capacity),('castle_used',used),('alliance_unit_visit_capacity',capacity)]:
            if defender.get(key,expected)!=expected:issue('defender.'+key,f'城堡数据不一致，应为 {expected}')
    full=None
    if scenario.get('configuration_policy')=='full-attack-defense-v1':
        from full_configuration import violations, configuration_choices
        issues.extend(violations(scenario))
        if th <= len(catalog('townhall_levels')): full=configuration_choices(th,scenario.get('attacker',{}).get('town_hall_lvl',th-1)+1)
    elif scenario.get('configuration_policy')=='input-levels-v1':
        from level_configuration import violations, configuration_choices
        issues.extend(violations(scenario))
        full=configuration_choices(scenario)
    return {'townhall':th,'attacker_townhall':scenario.get('attacker',{}).get('town_hall_lvl',th-1)+1,'defender_townhall':th,'known_bounds_passed':not issues,'issues':issues,'advisories':advisories,'objects':objects,'heroes':heroes,'full_configuration':full,
        'castle':{'capacity':capacity,'used':used,'level':cc['lvl']+1 if cc else None},
        'fully_verified':False,'training_eligible':False,'unverified_rules':['全部槽位/编辑功能的完整阵型检查（主槽位保存链已另行验证）','援军特殊兵种资格与完整捐赠上下文','防守英雄槽位及跨字段配置完整性','模式、朝向及特殊建筑依赖的全部组合']}


def edit(scenario, operation):
    result=deepcopy(scenario);policy=result.pop('configuration_policy',None);op=operation['op']
    if policy=='full-attack-defense-v1' and op in ('level','hero_level','maximize_levels'):
        raise ValueError('满攻满防模式固定最高合法等级，不能单独修改等级')
    if op=='input_configuration':
        from level_configuration import prepare
        result=prepare(scenario,operation.get('defender_townhall',operation.get('townhall')),operation.get('selection'),attacker_th=operation.get('attacker_townhall'))
    elif op=='full_configuration':
        from full_configuration import prepare
        result=prepare(result,operation.get('defender_townhall',operation.get('townhall')),operation.get('selection'),attacker_th=operation.get('attacker_townhall'))
    elif op=='maximize_levels':
        from scenario_level_profile import maximize_levels
        result=maximize_levels(result)
    elif op=='level':
        ident=integer(operation['object_id'],500000000,510999999)
        group=operation['group']
        if group not in ('buildings','traps'):raise ValueError('Unsupported object group')
        matches=[o for o in result['layout'][group] if o['id']==ident]
        if len(matches)!=1:raise ValueError('Object not found')
        obj=matches[0]
        if obj['data']==1000001:raise ValueError('大本营等级变化需要单独生成对应本数配置')
        level=integer(operation['level'],1,len(record(group,obj['data'])['rows']))
        obj['lvl']=level-1
        ammo=int(level_value(record(group,obj['data']),level-1,'AmmoCount','0'))
        if obj.get('ammo',0)>ammo:raise ValueError('当前弹药超过新等级容量，请同时提供合法弹药数量')
    elif op=='mode':
        group=operation['group']
        if group not in ('buildings','traps'):raise ValueError('Unsupported group')
        obj=next((o for o in result['layout'][group] if o['id']==operation['object_id']),None)
        if obj is None:raise ValueError('Object not found')
        meta=record(group,obj['data']);field=operation['field']
        if field=='attack_mode' and mode_field_for(meta,group)=='attack_mode':
            value=operation['value']
            if type(value) is not bool:raise ValueError('Expected native boolean mode')
        elif field=='air_mode' and mode_field_for(meta,group)=='air_mode':
            value=operation['value']
            if type(value) is not bool:raise ValueError('Expected native boolean mode')
        elif field=='aim_angle':
            step=int(level_value(meta,obj['lvl'],'AimRotateStep','0'))
            value=integer(operation['value'],0,359)
            if not step or value%step:raise ValueError('Unsupported native aim step')
        else:raise ValueError('此对象不支持该模式字段')
        obj[field]=value
    elif op=='reinforcements':
        rows=operation['units']
        if not isinstance(rows,list) or len(rows)>100:raise ValueError('Invalid reinforcements')
        result.setdefault('defender',{})['alliance_units']=deepcopy(rows)
    elif op=='hero_level':
        data=integer(operation['data'],28000000,28999999);level=integer(operation['level'],1,len(record('heroes',data)['rows']))
        rows=result.setdefault('defender',{}).setdefault('hero_upgrade',[])
        matches=[h for h in rows if h['id']==data]
        if len(matches)!=1:raise ValueError('Expected one configured defending hero')
        matches[0]['cnt']=level-1
        for b in result['layout']['buildings']:
            if b['data']==1000071:
                for i in range(b.get('numHeroes',0)):
                    if b.get(f'hero{i}',{}).get('hero_global_id')==data:b[f'heroLevel{i}']={'hero_level':level-1}
    elif op=='randomize':
        seed=integer(operation['seed'],0,2147483647);rng=random.Random(seed)
        # Swap equal footprints: preserve every object, stock, level and gap.
        # This is a host scenario sampler, not the original editor/move command.
        buckets={}
        for group in ('buildings','traps','heroFlags'):
            table='hero_flags' if group=='heroFlags' else group
            for obj in result['layout'].get(group,[]):
                if obj['data']==1000001:continue
                meta=record(table,obj['data']);shape=tuple(int(level_value(meta,obj['lvl'],k,'1')) for k in ('Width','Height'))
                buckets.setdefault(shape,[]).append(obj)
        for items in buckets.values():
            positions=[(o['x'],o['y']) for o in items];rng.shuffle(positions)
            for obj,(x,y) in zip(items,positions):obj.update(x=x,y=y)
        result['layout_seed']=seed
        result['actions']=[]
    else:raise ValueError('Unsupported configuration operation')
    if policy=='full-attack-defense-v1' and op not in ('full_configuration','input_configuration'):
        from full_configuration import prepare
        result=prepare(result)
    full_policy=result.pop('configuration_policy',None)
    from extended_scenario import validate_scenario
    result=validate_scenario(result)
    # Keep the original avatar input consistent with the configured castle.
    cc=next((b for b in result['layout']['buildings'] if b['data']==1000014),None)
    if cc:
        avatar=result.setdefault('defender',{});capacity=int(level_value(record('buildings',1000014),cc['lvl'],'HousingSpace','0'))
        used=sum(int(level_value(record('characters',u['id']),u['lvl'],'HousingSpace','0'))*u['cnt'] for u in avatar.get('alliance_units',[]) if u['id']//1000000==4)
        avatar.update(castle_lvl=cc['lvl'],castle_total=capacity,castle_used=used,alliance_unit_visit_capacity=capacity)
    from extended_scenario import validate_scenario
    result['configuration_policy']=full_policy if full_policy in ('full-attack-defense-v1','input-levels-v1') else policy if policy=='input-levels-v1' else 'defense-bounds-v1'
    result=validate_scenario(result)
    report=inspect(result)
    if report['issues']:raise ValueError('; '.join(i['message'] for i in report['issues']))
    return {'scenario':result,'constraints':report}
