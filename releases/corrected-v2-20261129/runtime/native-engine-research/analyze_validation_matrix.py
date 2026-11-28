"""Check resource-backed HP/levels and observed spell effects, not just commands."""
import csv
import gzip
import json
from engine_runtime import OUT

MATRIX=OUT/'matrix'


def trace(identifier):
    with gzip.open(MATRIX/(identifier+'.run1.json.gz'),'rt') as stream:return json.load(stream)


def level_values(filename, column):
    result={}; data=None;level=0
    for row in list(csv.DictReader((OUT/'decoded-assets/logic'/filename).open()))[1:]:
        if row['Name']:
            data=int(row['GlobalID']);level=0
        level+=1
        if row.get(column):result[data,level]=int(row[column])
    return result


def changes(report, kind, rising):
    previous={};result=[]
    for frame in report['frames']:
        for entity in frame['entities']:
            hp=entity.get('hp_raw')
            if hp is None:continue
            old=previous.get(entity['id'])
            if old is not None and entity['kind']==kind and ((hp>old) if rising else (hp<old)):
                result.append({'step':frame['step'],'id':entity['id'],'data':entity['data'],
                               'before_raw':old,'after_raw':hp,'difference_raw':hp-old})
            previous[entity['id']]=hp
    return result


def main():
    summary=json.loads((MATRIX/'validation-summary.json').read_text())
    assert summary['complete'] and summary['all_passed']
    hp=level_values('characters.csv','Hitpoints')
    building_hp=level_values('buildings.csv','Hitpoints')
    checks=[];building_checks=[]
    for case in summary['cases']:
        report=trace(case['id'])
        for item in report['scenario']['army']:
            if case['expected']=='reject':continue
            expected=hp[item['data'],item['level']]*100
            actual=case['observed_spawn_max_hp_raw'].get(str(item['data']))
            checks.append({'case':case['id'],'data':item['data'],'level':item['level'],
                           'csv_expected_hp_raw':expected,'observed_hp_raw':actual,'passed':expected==actual})
        layout=report['scenario'].get('layout',{'buildings':[{'id':500000000,'data':1000001,'lvl':1},{'id':500000001,'data':1000008,'lvl':0}]})
        for entity in report['frames'][0]['entities']:
            if entity['kind']!=0:continue
            configured=next(b for b in layout['buildings'] if b['id']==entity['id'])
            expected=building_hp[entity['data'],configured['lvl']+1]*100
            actual=entity['max_hp_raw']
            building_checks.append({'case':case['id'],'data':entity['data'],'level':configured['lvl']+1,
                                    'csv_expected_hp_raw':expected,'observed_hp_raw':actual,'passed':expected==actual})
    effects=[]
    baseline=trace('baseline')
    damage=level_values('spells.csv','Damage')
    for level in (1,3):
        identifier=f'spell-26000000-level-{level}'
        observed=next(x for x in changes(trace(identifier),0,False) if x['id']==500000001)
        effects.append({'case':identifier,'check':'Lightning damage vs original spell CSV',
                        'expected_raw':damage[26000000,level]*100,'observed_raw':-observed['difference_raw'],
                        'passed':damage[26000000,level]*100==-observed['difference_raw'],'evidence':observed})
        identifier=f'spell-26000001-level-{level}'
        healed=changes(trace(identifier),1,True)
        effects.append({'case':identifier,'check':'Native troop HP rises after Healing',
                        'healing_events':len(healed),'example':healed[:1],'passed':bool(healed)})
        identifier=f'spell-26000002-level-{level}'
        end=trace(identifier)['final_step']
        effects.append({'case':identifier,'check':'Rage changes battle timing vs no-spell control',
                        'baseline_end_step':baseline['final_step'],'spell_end_step':end,'passed':end<baseline['final_step']})
        identifier=f'spell-26000005-level-{level}'
        ordinary=changes(baseline,1,False)[0]['step'];frozen=changes(trace(identifier),1,False)[0]['step']
        effects.append({'case':identifier,'check':'Freeze delays first cannon damage',
                        'baseline_first_damage_step':ordinary,'freeze_first_damage_step':frozen,'passed':frozen>ordinary})
        identifier=f'spell-26000011-level-{level}'
        end=trace(identifier)['final_step']
        effects.append({'case':identifier,'check':'Haste changes battle timing vs no-spell control',
                        'baseline_end_step':baseline['final_step'],'spell_end_step':end,'passed':end<baseline['final_step']})
    healer_events=changes(trace('mixed-healer'),1,True)
    effects.append({'case':'mixed-healer','check':'Native friendly troop HP rises with Healer',
                    'healing_events':len(healer_events),'example':healer_events[:1],'passed':bool(healer_events)})
    control,jump=trace('wall-control'),trace('wall-jump')
    effects.append({'case':'wall-jump','check':'Jump changes walled battle timing vs identical layout without spell',
                    'control_end_step':control['final_step'],'jump_end_step':jump['final_step'],
                    'passed':jump['final_step']<control['final_step']})
    report={'hp_level_checks':checks,'building_hp_checks':building_checks,'spell_effect_checks':effects,
            'all_passed':all(x['passed'] for x in checks+building_checks+effects),
            'frame_pairs_compared':sum(c['frames_compared'] for c in summary['cases']),
            'complete_attack_cases':sum(c['completed_battle'] for c in summary['cases']),
            'invalid_placement_cases':sum(c['expected']=='reject' for c in summary['cases']),
            'limits':['No official same-version reference trace: repetition is determinism, not official fidelity.',
                      'Poison cases validate cast/inventory/lifetime/repetition only; no defending troops were provided, so poison damage/slow is not validated.',
                      'Representative 48 scenarios, not full Cartesian product or all troop/spell/mechanic coverage.',
                      'Each frame means one original subtick, not a rendered video frame.',
                      'Resets use independent processes and resource checkpoint; native in-process teardown remains unverified.']}
    (MATRIX/'mechanics-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(len(checks),'troop HP/level checks;',len(building_checks),'building HP checks;',len(effects),'effect checks; passed:',report['all_passed'])
    print('failed checks:',[x for x in checks+building_checks+effects if not x['passed']])
    if not report['all_passed']:raise SystemExit(1)

if __name__=='__main__':main()
