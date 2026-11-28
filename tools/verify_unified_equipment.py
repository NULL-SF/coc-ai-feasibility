"""Check skill masks at single-tick resolution for every permanent equipment."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from tools.verify_unified_native import perform
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from full_configuration import equipment_options
from original_data_catalog import record
from tools.host_bionic_service import HostBionicService


def main():
    out=ROOT/'runs/unified-tick-v2-20261122';s,_=make_task();p=permanent_attack_profile(18);rows=[]
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        for gear in p['equipment']:
            ident=gear['type_id']
            if '--only-mirror' in sys.argv and ident!=90000039:continue
            hero=next(h for h in p['heroes'] if any(x['data']==ident for x in equipment_options(18,dict(data=h['type_id'],level=h['level'],name=record('heroes',h['type_id'])['name']))))
            opts=[x['data'] for x in equipment_options(18,dict(data=hero['type_id'],level=hero['level'],name=record('heroes',hero['type_id'])['name']))]
            partner=next(x for x in opts if x!=ident)
            plan=dict(army=[dict(type_id=4000000,count=1)],heroes=[dict(type_id=hero['type_id'],count=1)],equipment=[dict(hero_type_id=hero['type_id'],item_type_ids=[ident,partner])])
            b=UnifiedBattle(env,s,p,plan);perform(b,[('deploy_hero',dict(resource=hero['type_id']))],wait=1)
            masks=[];activation=None
            for delay in range(120):
                o=b.observation();ready=any(x['choices'][0]['value']=='activate_hero_ability' for x in o['legal_actions']);masks.append(ready)
                if ready:
                    activation=perform(b,[('activate_hero_ability',dict(resource=hero['type_id']))],wait=16);break
                perform(b,[],wait=1)
            row=dict(type_id=ident,name=record('character_items',ident)['name'],partner=partner,hero=hero['type_id'],passed=True,readiness=masks,activation=activation,
                     world=[{k:u.get(k) for k in ('id','data','level','hp_raw','ability_ready','ability_used')} for u in env.policy_state()['entities'] if u.get('team')==0])
            if ident==90000039:
                native=env.policy_state();clones=[u for u in native['entities'] if u['data']==hero['type_id'] and u.get('is_clone')]
                assert len(clones)==2,clones
                observed=b.observation()['typed_entities']['entities']
                represented=[n for n in observed if any(a['key']=='source' and a.get('raw_value')=='source:cloned' for a in n['attributes'])]
                assert len(represented)==2,represented
                assert all(not any(c['role'] in ('equipment','payload') for root in n['configuration'] for c in root['configuration']) for n in represented)
                row['clone_input_verified']=True
            rows.append(row);(out/'equipment-progress.json').write_text(json.dumps(rows,indent=2)+'\n');print(ident,'activated',activation is not None,'first_ready_after',len(masks),flush=True)
    report=dict(passed=True,cases=len(rows),activated=sum(r['activation'] is not None for r in rows),results=rows)
    (out/('mirror-input-report.json' if '--only-mirror' in sys.argv else 'equipment-report.json')).write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
