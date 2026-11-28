"""Two compact original headless fixtures; report acceptance separately from effects."""
import json
import subprocess
import sys
from engine_runtime import ROOT, OUT
from original_data_catalog import catalog, record, level_value
from audit_feature_coverage import category


def main():
    home=json.loads((OUT/'th11-comprehensive.json').read_text())
    characters=[m for m in catalog('characters').values() if category('characters',m) in ('home_troop','super_troop')]
    spells=[m for m in catalog('spells').values() if category('spells',m)=='home_spell']
    heroes=[m for m in catalog('heroes').values() if category('heroes',m)=='home_hero']
    output=ROOT/'android-runtime'
    summary=[]
    for index,selected_heroes in enumerate((heroes[:3],heroes[3:])):
        army=characters if index==0 else [characters[0]]
        selected_spells=spells if index==0 else []
        scenario={'id':f'all-main-smoke-{index+1}','title':'Original command smoke fixture; not official army legality',
            'layout':home['layout'],'army':[{'data':m['id'],'level':len(m['rows']),'count':1} for m in army],
            'spells':[{'data':m['id'],'level':len(m['rows']),'count':1} for m in selected_spells],
            'heroes':[{'data':m['id'],'level':len(m['rows']),'count':1} for m in selected_heroes],
            'attacker':{'town_hall_lvl':17,'hero_states':[{'id':m['id'],'cnt':3} for m in selected_heroes],
                'hero_upgrade':[{'id':m['id'],'cnt':len(m['rows'])-1} for m in selected_heroes],
                'home_village_hero_line_up':[m['id'] for m in selected_heroes]},
            'defender':home['defender'],'actions':[]}
        for i,m in enumerate(army):scenario['actions'].append({'step':i*3,'kind':'troop','data':m['id'],'x':1,'y':5+i%34})
        for i,m in enumerate(selected_heroes):scenario['actions'].append({'step':160+i*3,'kind':'hero','data':m['id'],'x':1,'y':15+i*3})
        for i,m in enumerate(selected_spells):scenario['actions'].append({'step':220+i*8,'kind':'spell','data':m['id'],'x':23,'y':23})
        path=OUT/f'all-main-smoke-{index+1}.json';path.write_text(json.dumps(scenario,indent=2))
        report_path=output/f'all-main-smoke-{index+1}-report.json'
        subprocess.run([sys.executable,str(ROOT/'native-engine-research/probe_extended_inputs.py'),str(path),
            '--steps','600','--snapshot-stride','1','--output',str(report_path)],check=False)
        report=json.loads(report_path.read_text())
        results={r['pointer']:r['result'] for r in report.get('command_results',[])}
        queued={q['data']:q for q in report.get('queued',[])}
        appeared={e['data'] for f in report.get('frames',[]) for e in f['entities']}
        initial_ids={e['id'] for e in report.get('initial',{}).get('entities',[])}
        first_born={}
        for frame in report.get('frames',[]):
            for entity in frame['entities']:
                if entity['id'] not in initial_ids:
                    first_born.setdefault(entity['data'],entity)
        for m in army+selected_heroes+selected_spells:
            q=queued.get(m['id']);code=results.get(q.get('pointer')) if q else None
            # Native pointer formatting is recorded by the original queue helper.
            if q and code is None:
                pointer=q.get('pointer')
                for r in report.get('command_results',[]):
                    if int(r['pointer'],16)==(int(pointer,16) if isinstance(pointer,str) else pointer):code=r['result'];break
            table='heroes' if m['id']//1000000==28 else 'spells' if m['id']//1000000==26 else 'characters'
            hp=level_value(record(table,m['id']),len(m['rows'])-1,'Hitpoints')
            entity=first_born.get(m['id'],{})
            expected_hp=int(hp)*100 if hp else None
            summary.append({'data':m['id'],'name':m['name'],'level':len(m['rows']),
                'command_result':code,'entity_observed':m['id'] in appeared,'run_error':report.get('error'),
                'expected_base_hp_raw':expected_hp,'observed_birth_max_hp_raw':entity.get('max_hp_raw'),
                'birth_base_hp_equal_csv':entity.get('max_hp_raw')==expected_hp if expected_hp is not None else None,
                'effect_specific_verified':False,'evidence':report_path.name})
    result={'official_client_reference':False,'scope':'Maximum CSV level command/load smoke only, two shared fixtures; not full mechanics or official legality',
            'items':summary,'accepted':sum(x['command_result']==0 for x in summary),
            'not_accepted_or_not_reached':sum(x['command_result']!=0 for x in summary)}
    (output/'all-main-feature-smoke-summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='items'},ensure_ascii=False))


if __name__=='__main__':main()
