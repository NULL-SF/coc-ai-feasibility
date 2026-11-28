"""Exercise every ordinary TH18 troop/spell/hero/siege through spatial actions."""
import sys,json,time
from copy import deepcopy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle,SpatialObserver,native_actions,attack_options_from_scenario,army_plan_from_scenario
from full_configuration import choices,equipment_options
from level_configuration import sync_equipment
import numpy as np

def main():
    base=json.loads((ROOT/'android-runtime/input-levels-audit/mixed-scenario.json').read_text())
    base['actions']=[];options=choices(18);results=[];began=time.monotonic()
    cases=[(kind,row) for kind,key in [('troop','army'),('spell','spells'),('hero','heroes')] for row in options[key]]
    with HeadlessBattle(policy_observer=True,reuse_runtime=True,max_resident_episodes=128) as env:
        for kind,row in cases:
            s=deepcopy(base);s['army']=[dict(data=4000000,level=1,count=1)];s['spells']=[];s['heroes']=[]
            s['attacker']['alliance_units']=[]
            level=1
            actual='siege' if row.get('siege') else kind
            s[{'troop':'army','spell':'spells','hero':'heroes'}[kind]]=[dict(data=row['data'],level=level,count=1)]
            if actual=='siege':s['army'].append(dict(data=4000000,level=1,count=1))
            if kind=='hero':
                gear=equipment_options(18,dict(data=row['data'],name=row['name'],level=level))[:2]
                sync_equipment(s,{'equipment':{str(row['data']):[dict(data=g['data'],level=1) for g in gear]}})
            profile=attack_options_from_scenario(s);plan=army_plan_from_scenario(s)
            env.reset(s,attack_options=profile,army_plan=plan);observer=SpatialObserver(env.initial_scenario,profile)
            obs=observer.build(env.frame,env.policy_state())
            index=next(i for i,r in enumerate(obs['resources']) if r['kind']==actual and r['type_id']==row['data'])
            r=obs['resources'][index];allowed=np.flatnonzero(r['position_mask']);target=24*48+1
            cell=int(min(allowed,key=lambda c:abs(c%48-target%48)+abs(c//48-target//48)))
            action=dict(resource=index,cell=cell,count_index=0)
            batch=env.advance(8,native_actions(obs,action));observer.record(batch['commands'],dict(kind=actual,**action))
            assert len(batch['commands'])==1 and batch['commands'][0]['result']==0,batch['commands']
            obs=observer.build(env.frame,env.policy_state())
            for e in obs['entities']:
                if e['type_id']==row['data'] and e['team']==0 and e['category']=='unit':assert e['level']==level,e
            result=dict(kind=actual,data=row['data'],name=row['name'],level=level,result=0)
            if kind=='hero':
                ready=[(i,r) for i,r in enumerate(obs['resources']) if r['kind']=='ability' and r['type_id']==row['data']]
                if ready:
                    b=env.advance(8,native_actions(obs,dict(resource=ready[0][0],count_index=0)))
                    assert b['commands'][0]['result']==0,b['commands'];result['ability_result']=0
            results.append(result);print(json.dumps(result),flush=True)
    report=dict(passed=True,cases=len(results),results=results,wall_seconds=time.monotonic()-began,
        scope='Every ordinary TH18 catalog option at level 1; native acceptance, not tactical effectiveness or every equipment combination')
    (ROOT/'android-runtime/spatial-audit/catalog-actions.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(results))),flush=True)
if __name__=='__main__':main()
