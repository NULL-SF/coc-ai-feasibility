"""Local layout catalog and pinned full-defense import adapter.

Only authoring data is transformed; battle and layout-editor commands stay native.
"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from input_validation import integer
from original_data_catalog import record, level_value
from full_configuration import prepare, stock, MAX_TOWNHALL
from defense_configuration import max_level
from extended_scenario import validate_scenario
from defense_configuration import context, inspect, mode_field_for

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT/'datasets/base-layouts/raw/enjoyop2-clash-of-clans-data-assets/repository'
VERSION = 'v18.200.9'
FULL_DEFENSE = ROOT/'datasets/base-layouts/full-defense'


def unwrap(value):
    if not isinstance(value, dict):
        raise ValueError('阵型 JSON 须为对象')
    for key in ('scenario', 'layout'):
        if isinstance(value.get(key), dict):
            value = value[key]
    if not isinstance(value.get('buildings'), list):
        raise ValueError('未找到 buildings 数组。请上传原始布局或本工具导出的场景 JSON。')
    return value


def townhall(layout):
    halls = [o for o in layout['buildings'] if isinstance(o, dict) and o.get('data') == 1000001]
    if len(halls) != 1:
        raise ValueError('导入阵型必须恰好包含一个主世界大本营')
    return integer(halls[0].get('lvl'), 0, MAX_TOWNHALL-1)+1


def placement_key(layout):
    return json.dumps([sorted([(o.get('data'), o.get('x'), o.get('y')) for o in layout.get(g, [])], key=str)
                       for g in ('buildings', 'traps')], separators=(',', ':'))


@lru_cache(None)
def _raw_entries():
    path = REPOSITORY/'ALL_LEVELS.json'
    if not path.exists():
        return {}
    result = {}; seen = set()
    references = json.loads(path.read_text())['files']
    # Put the ordinary full-townhall presets ahead of test and challenge maps.
    references.sort(key=lambda i: (not Path(i['file']).name.startswith('townhall'), '/test/' not in i['file'], i['file']))
    for entry in references:
        if not entry['file'].startswith(VERSION+'/level/'):
            continue
        rel = Path(entry['file'].split('/level/', 1)[1])
        source = REPOSITORY/'ALL_LEVELS'/rel.parent/(rel.stem+' - '+entry['sha']+'.json')
        if not source.exists():
            continue
        try:
            raw = json.loads(source.read_text()); th = townhall(raw)
            if not all('x' in o and 'y' in o for g in ('buildings','traps') for o in raw.get(g, [])):
                continue
            key = (th, placement_key(raw))
            if key in seen:
                continue
            seen.add(key)
            ident = hashlib.sha256(str(source.relative_to(REPOSITORY)).encode()).hexdigest()[:24]
            kind = 'preset' if rel.name.startswith('townhall') else 'test' if 'test' in rel.parts else 'challenge' if 'challenge' in rel.name else 'npc' if rel.name.startswith('npc') else 'other'
            label = f'{th} 本预设' if rel.name == f'townhall{th}.json' else rel.stem
            result[ident] = {'id':ident, 'name':label, 'filename':rel.name, 'townhall':th, 'kind':kind,
                             'buildings':len(raw['buildings']), 'walls':sum(o.get('data')==1000010 for o in raw['buildings']),
                             'traps':len(raw.get('traps', [])), 'version':VERSION, '_path':source}
        except (ValueError, TypeError, KeyError):
            continue
    return result


@lru_cache(maxsize=1)
def _materialized_entries(manifest_text):
    manifest = json.loads(manifest_text)
    if manifest.get('schema_version') != 1 or manifest.get('configuration_policy') != 'full-attack-defense-v1':
        raise ValueError('满防阵型数据集版本不受支持，请重新生成数据集')
    result = {}
    for entry in manifest['entries']:
        ident = entry['id']
        if (not isinstance(ident, str) or len(ident) != 24 or
                any(c not in '0123456789abcdef' for c in ident) or ident in result):
            raise ValueError('满防阵型数据集条目 ID 无效或重复')
        integer(entry['townhall'], 1, MAX_TOWNHALL)
        result[ident] = dict(entry, _path=FULL_DEFENSE/'layouts'/(ident+'.json'))
    if len(result) != manifest['entry_count']:
        raise ValueError('满防阵型数据集条目数量不一致')
    return result


def _entries():
    return _raw_entries()


def entries(th=None):
    if th is not None:
        integer(th, 1, MAX_TOWNHALL)
    return [{k:v for k,v in e.items() if k!='_path'} for e in _entries().values() if th is None or e['townhall']==th]


def read_entry(ident):
    if not isinstance(ident, str) or ident not in _entries():
        raise ValueError('阵型不存在，请重新打开阵型库')
    entry = _entries()[ident]
    payload = entry['_path'].read_bytes()
    return unwrap(json.loads(payload)), {k:v for k,v in entry.items() if k!='_path'}


def _reserve_missing(layout, th, desired):
    def dimensions(group, obj):
        meta=record(group,obj['data'])
        level=th-1 if obj['data']==1000001 else max_level(meta,th)-1
        return tuple(int(level_value(meta,level,k,'1')) for k in ('Width','Height'))
    def area(group,obj):
        w,h=dimensions(group,obj)
        return {(x,y) for x in range(obj['x'],obj['x']+w) for y in range(obj['y'],obj['y']+h)}
    missing=[];claimed=set()
    existing=[(g,o) for g in ('buildings','traps') for o in layout[g]]
    # Keep valid large footprints before walls; only repair actual conflicts.
    for g,o in sorted(existing,key=lambda item: -(dimensions(*item)[0]*dimensions(*item)[1])):
        cells=area(g,o)
        if any(x<3 or y<3 or x>=47 or y>=47 for x,y in cells) or claimed&cells:
            o.pop('x',None);o.pop('y',None)
            w,h=dimensions(g,o)
            if w*h>1:missing.append((w*h,g,o,w,h,True))
        else:claimed|=cells
    for group in ('buildings','traps'):
        have=Counter(o['data'] for o in layout[group])
        for data,count in desired[group].items():
            for _ in range(max(0,count-have[data])):
                obj={'data':data,'lvl':0};w,h=dimensions(group,obj)
                if w*h>1:missing.append((w*h,group,obj,w,h,False))
    for _,group,obj,w,h,is_existing in sorted(missing,key=lambda x:-x[0]):
        occupied=[(g,o,area(g,o)) for g in ('buildings','traps') for o in layout[g] if 'x' in o]
        cells_to_objects={}
        for index,(_,_,cells) in enumerate(occupied):
            for cell in cells:cells_to_objects.setdefault(cell,set()).add(index)
        best=None
        for y in range(3,48-h):
            for x in range(3,48-w):
                cells={(a,b) for a in range(x,x+w) for b in range(y,y+h)}
                indices=set().union(*(cells_to_objects.get(c,set()) for c in cells))
                hits=[occupied[i][:2] for i in sorted(indices)]
                if any(g=='buildings' and o['data']!=1000010 for g,o in hits):continue
                if best is None or len(hits)<len(best[2]):best=(x,y,hits)
                if not hits:break
            if best and not best[2]:break
        if best is None:raise ValueError('当前阵型缺少容纳新增建筑的空间，请在布阵中腾出空位后导入。')
        x,y,hits=best
        for _,o in hits:o.pop('x',None);o.pop('y',None)
        obj.update(x=x,y=y)
        if not is_existing:layout[group].append(obj)


def import_full_layout(scenario, value=None, entry_id=None):
    current = validate_scenario(scenario)
    if entry_id is not None:
        raw, source = read_entry(entry_id)
    else:
        raw = unwrap(value)
        source = {'name':'上传的 JSON', 'kind':'upload'}
    th = townhall(raw)
    if th != context(current):
        raise ValueError(f'此阵型为 {th} 本，请先将防守大本营切换为 {th} 本。进攻本数可保持不变。')
    version = raw.get('exp_ver', 1)
    if type(version) is not int or version not in (0, 1, 2):
        raise ValueError('不支持此阵型坐标版本')
    offset = 0 if version == 2 else 3
    desired = stock(th)
    layout = {'exp_ver':2, 'buildings':[], 'traps':[], 'heroFlags':[]}
    counts = Counter(); omitted = Counter(); adjusted_modes = 0
    for group in ('buildings', 'traps'):
        objects = raw.get(group, [])
        if not isinstance(objects, list) or len(objects)>1200:
            raise ValueError(group+' 须为最多 1200 个对象的数组')
        for row in objects:
            if not isinstance(row, dict):
                raise ValueError('阵型条目须为对象')
            data = integer(row.get('data'), 0, 200000000)
            x, y = integer(row.get('x'), -100, 200), integer(row.get('y'), -100, 200)
            integer(row.get('lvl', 0), -1, 200)
            if counts[(group,data)] >= desired[group].get(data, 0):
                omitted[(group,data)] += 1
                continue
            meta = record(group, data)
            obj = {'data':data, 'lvl':max(0,row.get('lvl',0)), 'x':x+offset, 'y':y+offset}
            for field in ('attack_mode', 'air_mode'):
                if field not in row:
                    continue
                if type(row[field]) not in (bool,int) or row[field] not in (False,True):
                    raise ValueError('防守模式须为布尔值或 0/1')
                if mode_field_for(meta,group)==field:
                    obj[field] = bool(row[field])
                elif row[field]:
                    adjusted_modes += 1
            step = int(level_value(meta, 0, 'AimRotateStep', '0'))
            if 'aim_angle' in row and step:
                angle = integer(row['aim_angle'], 0, 359)
                if angle % step:
                    raise ValueError('建筑朝向不符合原版旋转步长')
                obj['aim_angle'] = angle
            if data == 1000014 and row.get('mode') in (0,1):
                obj['mode'] = row['mode']
            if data == 1000001 and 'm_currentGuardians_0' in row:
                obj['m_currentGuardians_0'] = row['m_currentGuardians_0']
            layout[group].append(obj);counts[(group,data)] += 1
    # Keep the user's defending hero selection; import flag positions when present.
    raw_flags = raw.get('heroFlags', [])
    if not isinstance(raw_flags, list) or len(raw_flags)>20:
        raise ValueError('heroFlags 格式不正确')
    for i, flag in enumerate(current['layout'].get('heroFlags', [])):
        obj = {k:deepcopy(v) for k,v in flag.items() if k not in ('x','y')}
        if i<len(raw_flags):
            f=raw_flags[i]
            if not isinstance(f,dict):raise ValueError('英雄旗帜条目须为对象')
            obj.update(x=integer(f.get('x'),-100,200)+offset,y=integer(f.get('y'),-100,200)+offset)
        layout['heroFlags'].append(obj)
    # prepare preserves matching object positions, fills current stock, assigns max levels,
    # and only moves footprints that conflict or lie outside current bounds.
    seed = deepcopy(current);seed['layout'] = deepcopy(layout)
    try:
        result = prepare(seed)
    except ValueError as exc:
        if '满防数量无法放入' not in str(exc):raise
        # New full-defense buildings sometimes need a contiguous gap. Reserve
        # one by relocating the fewest walls/traps, instead of rejecting a useful
        # older layout or discarding its full wall structure.
        _reserve_missing(seed['layout'], th, desired)
        result = prepare(seed)
    # prepare groups objects by type, so compare by ordinal within each type.
    moved = 0; upgraded = 0
    for group in ('buildings','traps'):
        per_type = Counter()
        actual = {}
        for o in result['layout'][group]:
            actual[(o['data'],per_type[o['data']])] = o;per_type[o['data']] += 1
        per_type.clear()
        for obj in layout[group]:
            target=actual[(obj['data'],per_type[obj['data']])];per_type[obj['data']] += 1
            moved += (obj['x'],obj['y']) != (target['x'],target['y'])
            upgraded += obj['lvl'] != target['lvl']
    result = validate_scenario(result);constraints=inspect(result)
    if constraints['issues']:
        raise ValueError('; '.join(i['message'] for i in constraints['issues']))
    for obj in constraints['objects']:
        meta=record(obj['group'],obj['data'])
        obj.update({k.lower():int(level_value(meta,obj['level']-1,k,'1')) for k in ('Width','Height')})
    added = sum(len(result['layout'][g])-len(layout[g]) for g in ('buildings','traps'))
    summary = {'source':source, 'townhall':th, 'kept':sum(len(layout[g]) for g in ('buildings','traps'))-moved,
               'added':added, 'moved':moved, 'omitted':sum(omitted.values()), 'levels_updated':upgraded,
               'modes_adjusted':adjusted_modes, 'coordinate_offset':offset}
    return {'scenario':result, 'constraints':constraints, 'import_summary':summary}


def project_layout(raw):
    """Keep actual placed objects/levels, convert only legacy coordinates.

Home production queues and unplaced decorations are account inventory, not
objects in this battlefield. The source archive is never rewritten.
"""
    raw = unwrap(raw)
    version = raw.get('exp_ver', 1)
    if type(version) is not int or version not in (0, 1, 2): raise ValueError('不支持的原阵型坐标版本')
    offset = 0 if version == 2 else 3
    result = {'exp_ver': 2}; unplaced = 0
    for group in ('buildings','traps','heroFlags','obstacles','decos'):
        rows = raw.get(group, [])
        if not isinstance(rows, list) or len(rows)>1200: raise ValueError(group+' 须为对象数组')
        result[group] = []
        for row in rows:
            obj = deepcopy(row)
            if group in ('obstacles','decos') and obj.get('x') == obj.get('y') == -1:
                unplaced += 1; continue
            obj['x'] = integer(obj.get('x'), -100, 200)+offset
            obj['y'] = integer(obj.get('y'), -100, 200)+offset
            result[group].append(obj)
    if 'guardian_manager' in raw: result['guardian_manager'] = deepcopy(raw['guardian_manager'])
    result['units'] = []
    return result, offset, unplaced


def apply_layout(scenario, raw, supplied_defender=None):
    from level_configuration import input_policy, sync_castle, configuration_choices
    result = input_policy(scenario)
    result['layout_source'] = {'kind':'original-archive-or-upload','levels_preserved':True}
    result['layout'], offset, unplaced = project_layout(raw)
    th = townhall(raw)
    warnings = []
    # The pinned package supplies no decos table. Preserve these records in the
    # source archive, and report their exclusion from the combat projection.
    if result['layout'].get('decos') and not (ROOT/'native-engine-research/international-18.647.5/decoded-assets/logic/decos.csv').exists():
        warnings.append(f"固定资源未提供装饰物表，{len(result['layout']['decos'])} 个非战斗装饰物保留在来源归档，未载入战场。")
        result['layout']['decos'] = []
    previous = result.get('defender', {})
    defender = deepcopy(supplied_defender) if supplied_defender is not None else {}
    defender['town_hall_lvl'] = th-1
    # Avatar hero levels are not part of most archived village JSONs. Use
    # explicit Hero Hall rows where present, otherwise the native level-one
    # default, with a recorded warning rather than inventing max levels.
    levels = {h['id']:h['cnt'] for h in defender.get('hero_upgrade',[])}
    level_sources = {str(ident):'uploaded_avatar' for ident in levels}
    hall = next((o for o in raw['buildings'] if o['data']==1000071), None)
    if hall:
        for i in range(hall.get('numHeroes',0)):
            hero = hall.get(f'hero{i}',{}).get('hero_global_id')
            level = hall.get(f'heroLevel{i}',{}).get('hero_level')
            if hero is not None and level is not None:
                if hero not in levels:level_sources[str(hero)]='archive_hero_hall'
                levels.setdefault(hero,level)
    for flag in result['layout']['heroFlags']:
        ident = flag.get('m_defendingHero_0')
        if ident is not None and ident not in levels:
            levels[ident] = 0
            level_sources[str(ident)]='native_default_level_1'
            warnings.append(f'来源未提供英雄 {ident} 等级，使用原版默认 1 级；可在防守配置中修改。')
    defender['hero_upgrade'] = [{'id':ident,'cnt':level} for ident,level in levels.items()]
    defender.setdefault('hero_states',[{'id':ident,'cnt':3} for ident in levels])
    defender.setdefault('home_village_hero_line_up',[f['m_defendingHero_0'] for f in result['layout']['heroFlags'] if 'm_defendingHero_0' in f])
    # A layout-only import carries no castle troops: preserve the currently
    # supplied composition if it fits the new actual castle, or report it.
    defender.setdefault('alliance_units',deepcopy(previous.get('alliance_units',[])))
    cc = next((o for o in result['layout']['buildings'] if o['data']==1000014),None)
    defender['castle_lvl'] = max(0,cc['lvl']) if cc else 0
    result['defender'] = defender
    opts = configuration_choices(result)
    sync_castle(result,'defender',opts['defender_capacities'])
    result['actions'] = []
    result['layout_source'].update(defending_hero_level_sources=level_sources,
                                   warnings=warnings,coordinate_offset=offset,
                                   unplaced_decorations=unplaced)
    return result, offset, unplaced, warnings


def default_layout(scenario, th):
    entry = next((e for e in _raw_entries().values() if e['filename']==f'townhall{th}.json'),None)
    if entry is None: raise ValueError('未找到该本数的原始预设')
    # Changing defender town hall starts a new original preset without carrying
    # troops from a different castle tier into it.
    seed = deepcopy(scenario); seed.setdefault('defender',{})['alliance_units'] = []
    raw = json.loads(entry['_path'].read_text())
    return apply_layout(seed,raw)[0]


def import_layout(scenario, value=None, entry_id=None):
    from level_configuration import input_policy
    current = validate_scenario(input_policy(scenario))
    if entry_id is not None:
        raw, source = read_entry(entry_id); supplied_defender = None
    else:
        raw = unwrap(value); source = {'name':'上传的 JSON','kind':'upload'}
        container = value.get('scenario',value) if isinstance(value,dict) else {}
        supplied_defender = container.get('defender')
    th = townhall(raw)
    if th != context(current): raise ValueError(f'此阵型为 {th} 本，请先切换防守本数。')
    result, offset, unplaced, warnings = apply_layout(current,raw,supplied_defender)
    result['layout_source'].update({key:source[key] for key in ('id','name','kind','version') if key in source})
    result = validate_scenario(result); constraints = inspect(result)
    for obj in constraints['objects']:
        meta = record(obj['group'],obj['data'])
        obj.update({key.lower():int(level_value(meta,max(0,obj['level']-1),key,'1')) for key in ('Width','Height')})
    summary = {'source':source,'townhall':th,
               'kept':sum(len(raw.get(g,[])) for g in ('buildings','traps')),
               'added':0,'moved':0,'omitted':0,'levels_updated':0,'modes_adjusted':0,
               'coordinate_offset':offset,'unplaced_decorations':unplaced,'warnings':warnings,
               'configuration_policy':'input-levels-v1'}
    return {'scenario':result,'constraints':constraints,'import_summary':summary}
