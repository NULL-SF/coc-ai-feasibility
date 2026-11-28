"""Describe full fixed-validation failures for completed candidates, without test selection."""
import gzip,json,time
from collections import Counter
from pathlib import Path

def analyze(root,name):
    directory=root/name;summary=json.loads((directory/'summary.json').read_text());version=summary['selected_version']
    rows={}
    with gzip.open(directory/'episodes.jsonl.gz','rt') as stream:
        for line in stream:
            e=json.loads(line)
            if e['label']=='validation':rows[e['layout_id']]=e
    assert len(rows)==97
    assert abs(sum(e['stars'] for e in rows.values())/97-summary['full_validation']['mean_stars'])<1e-8
    assert abs(sum(e['damage'] for e in rows.values())/97-summary['full_validation']['mean_damage'])<1e-8
    groups={}
    for low,high in ((1,6),(7,11),(12,15),(16,18)):
        es=[e for e in rows.values() if low<=e['profile']['townhall_level']<=high]
        planned=[];deployed=[];spell_use=[];waits=[];composition=Counter();diversity=[]
        for e in es:
            units={u['type_id']:u for u in e['profile']['army'] if not u.get('siege')}
            pop=sum(u['count']*units[u['type_id']]['housing'] for u in e['plan']['army'] if u['type_id'] in units)
            counts=Counter(c['data'] for interval in e['journal'] for c in interval['commands'] if c['result']==0 and c['kind']=='troop' and c['data'] in units)
            used=sum(counts[k]*u['housing'] for k,u in units.items())
            planned.append(pop/max(1,e['profile']['capacities']['army_housing']));deployed.append(used/max(1,pop))
            diversity.append(sum(u['count']>0 for u in e['plan']['army'] if u['type_id'] in units))
            composition.update({u['type_id']:u['count']*units[u['type_id']]['housing'] for u in e['plan']['army'] if u['type_id'] in units})
            waits.append(e['action_counts']['wait']/max(1,e['decisions']))
            spells=sum(u['count'] for u in e['plan']['spells']);spell_use.append(e['action_counts']['spell']/max(1,spells))
        mean=lambda xs:sum(xs)/max(1,len(xs))
        groups[f'TH{low}-{high}']=dict(cases=len(es),mean_stars=mean([e['stars'] for e in es]),mean_damage=mean([e['damage'] for e in es]),three_star_rate=mean([e['stars']==3 for e in es]),zero_star_rate=mean([e['stars']==0 for e in es]),planned_regular_army_capacity_fraction=mean(planned),deployed_fraction_of_planned_regular_army=mean(deployed),spell_actions_per_planned_spell=mean(spell_use),voluntary_wait_fraction=mean(waits),mean_planned_regular_troop_types=mean(diversity),top_regular_troops_by_housing=[dict(type_id=k,housing=v,share=v/max(1,sum(composition.values()))) for k,v in composition.most_common(5)])
    return dict(run=name,version=version,full_validation=summary['full_validation'],by_townhall=groups)

def main():
    root=Path('runs/layout-exploration-20261116')
    existing=json.loads((root/'validation-failure-analysis.json').read_text()) if (root/'validation-failure-analysis.json').exists() else {'runs':[]}
    cached={r['run']:r for r in existing['runs']};names=['long-baseline','long-multiscale','long-entity-relations','long-adaptive-baseline']
    best=json.loads((root/'current-best-policy.json').read_text())['run']
    if best not in names:names.append(best)
    reports=[]
    for name in names:
        summary=json.loads((root/name/'summary.json').read_text());old=cached.get(name)
        if old and old['version']==summary['selected_version'] and old['full_validation']==summary['full_validation'] and all('top_regular_troops_by_housing' in g for g in old['by_townhall'].values()):reports.append(old)
        else:reports.append(analyze(root,name))
    result=dict(timestamp=time.time(),scope='Full 97-layout validation only; last validation episode per layout, checked against selected checkpoint full-validation means (episode version records learner version); descriptive diagnostics, not causal attribution. Army housing excludes siege, spell action ratio is not remaining inventory, and waiting stays legal.',runs=reports)
    (root/'validation-failure-analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
