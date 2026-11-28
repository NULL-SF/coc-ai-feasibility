"""Pin catalog scope and distinguish real evidence from merely loadable IDs."""
import json
from pathlib import Path
from engine_runtime import ROOT, OUT
from original_data_catalog import catalog


def category(table, row):
    b=row['base']
    if b.get('VillageType') in ('1','2'):
        return 'other_village'
    if b.get('Deprecated')=='TRUE' or b.get('DisableProduction')=='TRUE':
        return 'disabled_or_internal'
    if table=='heroes':
        return 'home_hero'
    if b.get('EnabledByCalendar')=='TRUE':
        return 'seasonal'
    if table=='characters':
        if b.get('IsSecondaryTroop')=='TRUE':
            return 'spawned'
        if b.get('ProductionBuilding')=='Siege Workshop':
            return 'siege'
        if b.get('ProductionBuilding') in ('Barracks','Dark Barracks'):
            return 'super_troop' if b.get('EnabledBySuperLicence')=='TRUE' else 'home_troop'
    elif b.get('ProductionBuilding') in ('Spell Factory','Dark Spell Factory'):
        return 'home_spell'
    return 'spawned_or_internal'


def main():
    scenario=json.loads((OUT/'th11-comprehensive.json').read_text())
    current={x['data']:x['level'] for key in ('army','spells','heroes') for x in scenario[key]}
    legacy={}
    for case in json.loads((OUT/'matrix/manifest.json').read_text())['cases']:
        for key in ('army','spells','heroes'):
            for item in case.get(key,[]):
                legacy.setdefault(item['data'],set()).add(item['level'])
    smoke={}
    path=ROOT/'android-runtime/all-main-feature-smoke-summary.json'
    if path.exists():
        for item in json.loads(path.read_text())['items']:
            smoke[item['data']]=item
    rows=[]
    for table in ('characters','spells','heroes'):
        for item in catalog(table).values():
            c=category(table,item)
            if c not in ('home_troop','super_troop','home_spell','home_hero','siege'):
                continue
            ident=item['id']
            rows.append({'data':ident,'name':item['name'],'category':c,'catalog_levels':len(item['rows']),
                'th11_full_trace_verified_level':current.get(ident),
                'historical_component_test_levels':sorted(legacy.get(ident,[])),
                'smoke_test':smoke.get(ident),
                'all_levels_verified':False,'all_mechanics_and_interactions_verified':False,
                'official_client_reference':False})
    result={'apk_version':'18.647.5','all_heroes_troops_spells_verified':False,
        'scope':'Pinned catalog main village; disabled, internal, event and other-village records classified separately; a command smoke test is not a mechanics proof.',
        'th11_verified_counts':{k:len(scenario[k]) for k in ('army','spells','heroes')},
        'catalog_counts':{c:sum(r['category']==c for r in rows) for c in sorted({r['category'] for r in rows})},
        'remaining':['Independent signed-client oracle','All levels and equipment combinations','Pets schema and effects','Siege loading/release/dependency validation','New hero abilities and native dependency coverage','Spell effect-specific assertions beyond command acceptance'],
        'items':rows}
    (ROOT/'android-runtime/feature-coverage-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='items'},ensure_ascii=False))


if __name__=='__main__':main()
