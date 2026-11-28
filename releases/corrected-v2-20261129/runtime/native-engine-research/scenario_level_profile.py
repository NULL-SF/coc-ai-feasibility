"""Table-derived maximum levels for an existing composition, never combat rules.

Does not invent units, increase stock, choose heroes/equipment or certify full
account legality. Every generated scenario still passes the bounded validator.
"""
from original_data_catalog import catalog,record,level_value
from defense_configuration import context,max_level,donation_limits


def maximize_levels(scenario):
    th=context(scenario)
    for group in ('buildings','traps'):
        for obj in scenario['layout'].get(group,[]):
            meta=record(group,obj['data'])
            maximum=th if obj['data']==1000001 else max_level(meta,th)
            if not maximum:raise ValueError(f"{meta['name']} 在 {th} 本尚未解锁")
            obj['lvl']=maximum-1
            ammo=int(level_value(meta,obj['lvl'],'AmmoCount','0'))
            if ammo or 'ammo' in obj:obj['ammo']=ammo
    buildings=catalog('buildings')
    def building_level(name,townhall):
        meta=next((m for m in buildings.values() if m['name']==name),None)
        return max_level(meta,townhall) if meta else 0
    def hero_level(ident,townhall):
        meta=record('heroes',ident)
        return min(max_level(meta,townhall,'RequiredTownHallLevel'),
                   max_level(meta,max_level(record('buildings',1000071),townhall),'RequiredHeroTavernLevel'))
    hall=next((b for b in scenario['layout']['buildings'] if b['data']==1000071),None)
    for row in scenario.get('defender',{}).get('hero_upgrade',[]):
        maximum=hero_level(row['id'],th)
        if not maximum:raise ValueError('Defending hero not unlocked')
        row['cnt']=maximum-1
        if hall:
            for i in range(hall.get('numHeroes',0)):
                if hall.get(f'hero{i}',{}).get('hero_global_id')==row['id']:
                    hall[f'heroLevel{i}']={'hero_level':maximum-1}
    attack_th=scenario.get('attacker',{}).get('town_hall_lvl',th-1)+1
    lab=building_level('Laboratory',attack_th)
    for group,table in (('army','characters'),('spells','spells')):
        for item in scenario[group]:
            meta=record(table,item['data'])
            production=level_value(meta,0,'ProductionBuilding')
            required=int(level_value(meta,0,'BarrackLevel' if group=='army' else 'SpellForgeLevel','0'))
            if building_level(production,attack_th)<required:
                raise ValueError(f"{meta['name']} 尚不可由 {attack_th} 本自行生产；援赠来源需单独配置")
            maximum=max_level(meta,lab,'LaboratoryLevel')
            if not maximum:raise ValueError('No researched level available')
            item['level']=maximum
    for item in scenario['heroes']:
        maximum=hero_level(item['data'],attack_th)
        if not maximum:raise ValueError('Attacking hero not unlocked')
        item['level']=maximum
    cc=next((b for b in scenario['layout']['buildings'] if b['data']==1000014),None)
    rules=donation_limits()
    for row in scenario.get('defender',{}).get('alliance_units',[]):
        if not row['cnt']:continue
        if not cc or row['id'] not in rules:raise ValueError('Native donation cap unavailable')
        row['lvl']=rules[row['id']]['max_level0_by_castle'][cc['lvl']]
    scenario['level_profile']={'townhall':th,'attacker_townhall':attack_th,
        'source':'pinned tables and original donation functions','composition_and_stock_unchanged':True,
        'equipment_maximized':False,'full_legality_verified':False}
    scenario['actions']=[]
    return scenario
