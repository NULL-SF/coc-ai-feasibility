"""Original graphical renderer executes v3's resolved native coordinates."""
import json
from pathlib import Path
import sys
import urllib.request
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import compile_army_plan
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
OUT=ROOT/'runs/network-v3-audit-20261123'
BASE='http://127.0.0.1:8766/api/'

def api(path,data=None):
    request=urllib.request.Request(BASE+path,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=150) as response:return json.load(response)

def main():
    report=json.loads((OUT/'integration.json').read_text());checks={r['name']:r for r in report['checks']}
    scenario,_=make_task();profile=permanent_attack_profile(18)
    scenario=compile_army_plan(scenario,profile,dict(army=[dict(type_id=4000000,count=8)],spells=[dict(type_id=26000053,count=2)]));scenario['actions']=[]
    api('create',dict(scenario=scenario,view_only=True))
    api('advance',dict(steps=8,actions=[],view_only=True))
    results=[]
    for name in ('native_deploy_troop','native_cast_spell','native_recall_redeploy'):
        commands=checks[name]['result']['commands'];actions=[]
        for c in commands:
            action={k:v for k,v in c.items() if k in ('kind','data','x','y','source','group_index','slot')};action['offset']=0
            if name=='native_recall_redeploy':
                from coc_battle.v3_positions import raw_coordinates,ENCODING
                a=checks[name]['action'];x,y=raw_coordinates(a['position'],ENCODING)
                action.update(data=0,source=next(t['value'] for t in a['choices'] if t['field']=='source'),
                              group_index=next(t['value'] for t in a['choices'] if t['field']=='group'),x=x/512,y=y/512)
            actions.append(action)
        r=api('advance',dict(steps=100 if name=='native_cast_spell' else 1,actions=actions,view_only=True))
        assert all(c['result']==0 for c in r['commands']),r
        hud=api('original-controls')
        results.append(dict(name=name,commands=r['commands'],recall_cards=sum(c['data']==26000053 and c['count']>0 for c in hud['cards'])))
        (OUT/(name+'-hud.json')).write_text(json.dumps(hud,indent=2)+'\n')
        (OUT/(name+'.jpg')).write_bytes(urllib.request.urlopen(BASE+'frame.jpg',timeout=30).read())
    assert results[1]['recall_cards']>results[2]['recall_cards'],results
    result=dict(passed=True,cases=results,scope='v3 sampled coordinates resolved to native commands, original 8766 graphics/HUD; Recall group appears then redeploys')
    (OUT/'display.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
