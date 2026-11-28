"""Immutable source-layout benchmark; split placement families before training."""
from collections import Counter,defaultdict
from copy import deepcopy
import hashlib
import json
import random
from pathlib import Path
from coc_battle import validate_attack_options
from .curriculum import make_task
import layout_library as library
from full_configuration import choices

ROOT=Path(__file__).resolve().parents[1]
ATTACK_POLICY='same-townhall-max-offense-v1'


def attack_profile(th,seed=0):
    """Explicit synthetic account options, not levels inferred from enemy data.

    Full unlocked regular catalog at the legal maximum for this town hall.
    Seed is retained for caller compatibility; attack levels are deterministic.
    No raw defense, scenario level, or owned-unit level is rewritten.
    """
    options=choices(th)
    def level(row):return row['level']
    heroes=[dict(type_id=r['data'],level=level(r),available_count=1) for r in options['heroes']]
    gear={}
    for h in options['heroes']:
        for r in h['equipment']:
            gear.setdefault(r['data'],dict(type_id=r['data'],level=r['level']))
    return validate_attack_options(dict(task='planner',townhall_level=th,castle_level=0,
        capacities=dict(army_housing=options['capacities']['army'],spell_housing=options['capacities']['spells'],
                        hero_slots=options['hero_slots'],own_siege_count=options['capacities']['own_siege']),
        army=[dict(type_id=r['data'],level=level(r),available_count=None) for r in options['army']],
        spells=[dict(type_id=r['data'],level=level(r),available_count=None) for r in options['spells']],
        heroes=heroes,equipment=list(gear.values())))


def reinforced_attack_profile(th,castle_level=None):
    """Explicit max-level account with original recipient-castle donation limits.

    Separate from the no-castle historical benchmark; never rewrites a defense.
    Fixed army plans choose actual donated troops, spells and siege from this.
    """
    from full_configuration import building
    from level_configuration import castle_options
    profile=attack_profile(th)
    castle=building('Clan Castle',th)[1] if castle_level is None else castle_level
    options=castle_options(choices(th),castle)
    profile['castle_level']=castle
    profile['capacities'].update(reinforcement_housing=options['capacities']['troops'],
        reinforcement_spell_housing=options['capacities']['donated_spells'],
        reinforcement_siege_count=options['capacities']['siege'])
    profile['reinforcements']=[dict(type_id=o['data'],level=o['level'],available_count=None) for o in options['reinforcements']]
    return validate_attack_options(profile)


def permanent_attack_profile(th, castle_level=None):
    """Complete permanent offense, including pets and selectable super troops."""
    from offense_options import permanent_choices
    from level_configuration import castle_options
    profile = reinforced_attack_profile(th, castle_level)
    options = castle_options(permanent_choices(th), profile['castle_level'])
    profile['army'] = [dict(type_id=o['data'], level=o['level'], available_count=None)
                       for o in options['army']]
    profile['reinforcements'] = [dict(type_id=o['data'], level=o['level'], available_count=None)
                                 for o in options['reinforcements']]
    profile['pets'] = [dict(type_id=o['data'], level=o['level']) for o in options['pets']]
    profile['super_troop_limit'] = options['super_troop_limit']
    return validate_attack_options(profile)


def build_catalog(output,*,include_special=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    base,_=make_task();valid=[];rejected=[];families=defaultdict(list)
    for entry in library.entries():
        from .layout_selection import exclusion_reason
        reason=None if include_special else exclusion_reason(entry)
        if reason:
            rejected.append(dict(entry=entry,error=reason,exclusion_type='source-purpose'))
            continue
        try:
            raw,_=library.read_entry(entry['id'])
            current=deepcopy(base);th=entry['townhall']
            current['layout']['buildings']=[dict(id=500000000,data=1000001,lvl=th-1,x=23,y=23)]
            current['defender']={'town_hall_lvl':th-1}
            scenario=library.import_layout(current,entry_id=entry['id'])['scenario']
            scenario.update(id='dataset-'+entry['id'],max_steps=16000,battle_mode='direct')
            profile=attack_profile(entry['townhall'],17)
            family=hashlib.sha256(library.placement_key(raw).encode()).hexdigest()
            item=dict(entry=entry,family=family,scenario=scenario,profile=profile)
            valid.append(item);families[family].append(item)
        except (ValueError,KeyError,TypeError) as exc:
            rejected.append(dict(entry=entry,error=str(exc)))
    # Family assignment is shared across TH levels to prevent geometric leakage.
    by_th=defaultdict(list)
    for family,items in families.items():by_th[min(i['entry']['townhall'] for i in items)].append(family)
    assigned={}
    for th,keys in sorted(by_th.items()):
        keys.sort(key=lambda k:hashlib.sha256(('split-v1:'+k).encode()).hexdigest())
        for i,k in enumerate(keys):assigned[k]='validation' if i%7==0 else 'test' if i%7==1 else 'train'
    for item in valid:item['split']=assigned[item['family']]
    payload=dict(schema='coc-original-layout-benchmark-v1',eligible=valid,rejected=rejected,
        summary=dict(raw=len(library.entries()),eligible=len(valid),rejected=len(rejected),
          townhalls=dict(Counter(i['entry']['townhall'] for i in valid)),
          kinds=dict(Counter(i['entry']['kind'] for i in valid)),
          splits=dict(Counter(i['split'] for i in valid))),
        attack_policy=ATTACK_POLICY,
        account_policy='explicit synthetic options; same TH legal maximum attack and equipment levels; no donated reinforcements',
        exclusion_policy='legacy input compatibility only' if include_special else 'ordinary-home-layouts-v1: source-purpose filter plus input compatibility; raw data unchanged',
        source_hashes={str(e['_path'].relative_to(ROOT)):hashlib.sha256(e['_path'].read_bytes()).hexdigest()
                       for e in library._raw_entries().values()})
    path=output/'catalog.json';path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    return payload


def task_from_record(item,seed):
    return deepcopy(item['scenario']),attack_profile(item['entry']['townhall'],seed)


def select_cases(catalog,split,count=18):
    groups=defaultdict(list)
    for item in catalog['eligible']:
        if item['split']==split:groups[item['entry']['townhall']].append(item)
    total=sum(map(len,groups.values()))
    if count>=total:return [r for r in catalog['eligible'] if r['split']==split]
    result=[]
    # Balance the prefix across town halls without repeating exhausted groups.
    # A large requested count must expand coverage, not reweight easy layouts.
    offset=0
    while len(result)<count:
        for th in sorted(groups):
            if offset<len(groups[th]):result.append(groups[th][offset])
            if len(result)==count:break
        offset+=1
    return result


def select_proportional_cases(catalog,split,count=18,seed=17):
    """Choose a fixed, no-replacement evaluation subset in train proportions."""
    train=Counter(r['entry']['townhall'] for r in catalog['eligible'] if r['split']=='train')
    groups=defaultdict(list)
    for record in catalog['eligible']:
        if record['split']==split:groups[record['entry']['townhall']].append(record)
    total=sum(map(len,groups.values()))
    if count>=total:return [r for r in catalog['eligible'] if r['split']==split]
    quota={th:count*train.get(th,0)/sum(train.values()) for th in groups}
    chosen={th:0 for th in groups}
    for _ in range(count):
        available=[th for th in groups if chosen[th]<len(groups[th])]
        th=max(available,key=lambda k:(quota[k]-chosen[k],-k))
        chosen[th]+=1
    result=[]
    for th,rows in sorted(groups.items()):
        rows=list(rows);random.Random(f'eval:{seed}:{split}:{th}').shuffle(rows)
        result.extend(rows[:chosen[th]])
    return result


def training_case(catalog,index,seed=17000):
    # One shuffled pass visits every training layout before the next pass.
    records=[r for r in catalog['eligible'] if r['split']=='train']
    random.Random(seed+index//len(records)).shuffle(records)
    return records[index%len(records)]


def townhall_balanced_training_case(catalog,index,shuffle_seed=None):
    """Cycle town halls and then visit shuffled placement families within each.

    Sampling is deterministic from the cursor and independent of policy choices.
    Single-layout town halls are necessarily reused; validation families never
    enter this list. Within a family, successive visits cycle its layouts.
    """
    if index < 0:raise ValueError('Training cursor must be nonnegative')
    by_th=defaultdict(lambda:defaultdict(list))
    for record in catalog['eligible']:
        if record['split']=='train':by_th[record['entry']['townhall']][record['family']].append(record)
    halls=sorted(by_th)
    if not halls:raise ValueError('No training layouts')
    visit=index//len(halls)
    if shuffle_seed is not None:
        random.Random(f'townhall-order:{shuffle_seed}:{visit}').shuffle(halls)
    th=halls[index%len(halls)]
    families=sorted(by_th[th]);epoch,slot=divmod(visit,len(families))
    random.Random(17000+th*1000003+epoch).shuffle(families)
    rows=by_th[th][families[slot]]
    return rows[epoch%len(rows)]
