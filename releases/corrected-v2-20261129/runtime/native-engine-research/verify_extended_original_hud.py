"""Additional original UI paths: direct CC troops and the remaining three heroes."""
import gzip
import json
from copy import deepcopy
from engine_runtime import ROOT, OUT
from verify_original_controls import card_click, world_click


def run(b):
    scenario=json.loads((OUT/'th11-comprehensive.json').read_text())
    scenario.update(id='native-hud-remaining-heroes',title='原版部署与技能验证 · 非正式军队合法性测试',army=[{'data':4000000,'count':1,'level':1}],spells=[],actions=[],
                    heroes=[{'data':28000004,'count':1,'level':20},{'data':28000006,'count':1,'level':20},{'data':28000007,'count':1,'level':10}])
    equipment={28000004:[90000006,90000007],28000006:[90000042,90000043],28000007:[90000052,90000053]}
    scenario['attacker']={
        'town_hall_lvl':17,'alliance_id_low':1,'castle_lvl':10,'castle_total':50,'castle_used':5,'alliance_unit_visit_capacity':50,
        'alliance_units':[{'id':4000000,'cnt':5,'lvl':0}],
        'hero_states':[{'id':h['data'],'cnt':3} for h in scenario['heroes']],
        'hero_upgrade':[{'id':h['data'],'cnt':h['level']-1} for h in scenario['heroes']],
        'home_village_hero_line_up':[h['data'] for h in scenario['heroes']],
        'character_items_claimed':[item for values in equipment.values() for item in values],
        'character_item_upgrades':[v for values in equipment.values() for item in values for v in (item,0)],
        'character_item_equipped_characters':[v for hero,values in equipment.items() for item in values for v in (item,hero)],
        'character_item_equipped_slots':[v for values in equipment.values() for slot,item in enumerate(values) for v in (item,slot)]}
    report={'official_client_reference':False,'scope':'Original UI activation at selected hero/equipment levels; not all equipment/effects/levels or official army legality', 'actions':[], 'error':None}
    try:
        b.create(scenario)
        b.camera({'op':'fit'})
        card_click(b,16000000);world_click(b,1,24)
        report['actions'].append(b.commands[-1]);assert b.commands[-1]['command_type']==7853 and b.commands[-1]['result']==0
        b.advance({'steps':120})
        assert sum(e['kind']==1 and e['data']==4000000 for e in b.frames[-1]['entities'])==5
        for index,h in enumerate(scenario['heroes']):
            data=h['data'];card_click(b,data);world_click(b,1,10+index*7)
            report['actions'].append(b.commands[-1]);assert b.commands[-1]['command_type']==7641 and b.commands[-1]['data']==data and b.commands[-1]['result']==0
        b.advance({'steps':30})
        for h in scenario['heroes']:
            card_click(b,h['data']);report['actions'].append(b.commands[-1])
            assert b.commands[-1]['command_type']==7060 and b.commands[-1]['data']==h['data'] and b.commands[-1]['result']==0
        b.advance({'steps':120})
        report.update(passed=True,step=b.env.step_index,all_ticks_retained=len(b.frames)==len(b.packed_frames)==b.env.step_index+1)
        report['spawned_entities']=[e for e in b.frames[-1]['entities'] if e['kind']==1 and e['village']==0]
        (ROOT/'android-runtime/original-controls-remaining-heroes.jpg').write_bytes(b.jpeg)
        with gzip.open(ROOT/'android-runtime/original-controls-remaining-heroes.json.gz','wt') as out:
            json.dump({'scenario':scenario,'frames':b.frames,'commands':b.commands},out,separators=(',',':'))
    except Exception as exc:report.update(error=str(exc),passed=False)
    (ROOT/'android-runtime/extended-original-hud-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('EXTENDED_HUD_RESULT',json.dumps({k:v for k,v in report.items() if k!='spawned_entities'}),flush=True)
    return report
