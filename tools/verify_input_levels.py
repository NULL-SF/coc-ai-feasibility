"""Audit preservation of real input levels and the complete original catalog."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'native-engine-research'))
from level_configuration import prepare,input_policy,configuration_choices
from extended_scenario import validate_scenario
import layout_library as lib


def mixed_scenario():
    original=json.loads((ROOT/'android-runtime/input-levels-audit/before/saved.json').read_text())['scenario']
    value=input_policy(original)
    for group in ('army','spells'):
        for item in value[group]:item['level']=max(1,item['level']-2)
    for item in value['heroes']:item['level']=max(1,item['level']-5)
    for group in ('buildings','traps'):
        for index,obj in enumerate(value['layout'][group]):
            if obj['data']==1000010 and index%3==0 or group=='traps' and index%2==0:
                obj['lvl']=max(0,obj['lvl']-1);obj.pop('minilvl',None)
            if obj.get('wp_lvl',0):obj['wp_lvl']-=1
    for side in ('attacker','defender'):
        for row in value[side].get('alliance_units',[]):row['lvl']=max(0,row['lvl']-1)
        for row in value[side].get('hero_upgrade',[]):row['cnt']=max(0,row['cnt']-5)
        upgrades=value[side].get('character_item_upgrades',[])
        for i in range(1,len(upgrades),2):upgrades[i]=max(0,upgrades[i]-2)
    for guardian in value['layout'].get('guardian_manager',{}).get('m_pGuardians',[]):
        guardian['m_pGuardianUpgradeLevel']=max(0,guardian['m_pGuardianUpgradeLevel']-1)
    options=configuration_choices(value)
    for side,key in [('attacker','reinforcements'),('defender','defender_reinforcements')]:
        if not value[side].get('alliance_units'):
            option=next(o for o in options[key] if o['data']==4000000)
            value[side]['alliance_units']=[{'id':4000000,'cnt':1,'lvl':max(option.get('min_level',1)-1,option['level']-3)}]
    return prepare(value)


def main():
    audit=ROOT/'android-runtime/input-levels-audit';audit.mkdir(exist_ok=True)
    mixed=mixed_scenario(); assert prepare(mixed)==mixed
    (audit/'mixed-scenario.json').write_text(json.dumps(mixed,ensure_ascii=False,indent=2)+'\n')
    assert mixed['configuration_policy']=='input-levels-v1'
    bad=deepcopy(mixed);bad['army'][0]['level']=200
    try:validate_scenario(bad)
    except ValueError:pass
    else:raise AssertionError('Unsupported unit level accepted')
    bad=deepcopy(mixed);bad['attacker']['hero_upgrade'][0]['cnt']-=1
    try:validate_scenario(bad)
    except ValueError:pass
    else:raise AssertionError('Conflicting hero levels accepted')
    results=[]
    for index,entry in enumerate(lib.entries(),1):
        current=deepcopy(mixed)
        current['layout']={'exp_ver':2,'buildings':[{'id':500000000,'data':1000001,'lvl':entry['townhall']-1,'x':23,'y':23}],'traps':[],'heroFlags':[]}
        current['defender']={'town_hall_lvl':entry['townhall']-1}
        try:
            raw,_=lib.read_entry(entry['id']);value=lib.import_layout(current,entry_id=entry['id'])
            for group in ('buildings','traps'):
                a,b=raw.get(group,[]),value['scenario']['layout'][group]
                assert len(a)==len(b)
                for source,target in zip(a,b):
                    assert source.get('lvl',0)==target['lvl'] and source['data']==target['data']
                    if 'id' in source:assert source['id']==target['id']
                    delta=value['import_summary']['coordinate_offset']
                    assert source['x']+delta==target['x'] and source['y']+delta==target['y']
            assert value['scenario']['attacker']==current['attacker']
            for group in ('army','spells','heroes'):assert value['scenario'][group]==current[group]
            assert all(value['import_summary'][k]==0 for k in ('added','omitted','moved','levels_updated'))
            results.append({'id':entry['id'],'townhall':entry['townhall'],'filename':entry['filename'],
                            'loadable':True,'warnings':value['import_summary']['warnings']})
        except (ValueError,KeyError,TypeError) as exc:
            results.append({'id':entry['id'],'townhall':entry['townhall'],'filename':entry['filename'],
                            'loadable':False,'error':str(exc)})
        if index%100==0:print('Original catalog checked',index,'/',len(lib.entries()),flush=True)
    report={'passed':True,'catalog_entries':len(results),'source_files_rewritten':0,
            'loadable':sum(r['loadable'] for r in results),'rejected_without_repairs':[r for r in results if not r['loadable']],
            'preservation_checks':['count','main level','type','source ID when present','placement modulo coordinate migration',
                                   'attacker avatar and army/spells/heroes','no added/removed/moved/upgraded defenses'],
            'mixed_levels_idempotent':True,'unsupported_and_conflicting_levels_rejected':True,'results':results}
    (audit/'raw-catalog.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('PASS preservation checks; original layouts loadable',report['loadable'],'/',len(results),flush=True)
    print('Unsupported source records:',Counter(r['error'] for r in report['rejected_without_repairs']),flush=True)


if __name__=='__main__':main()
