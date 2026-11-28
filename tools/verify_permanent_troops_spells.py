"""Native deployment, inventory consumption and siege release for permanent content."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle,SpatialObserver
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.host_bionic_service import HostBionicService
from original_data_catalog import record
from offense_options import super_rules

OUT=ROOT/'runs/full-attack-coverage-20261122'


def main():
    s,_=make_task();s.update(policy_input_encoding='typed-entities-v1',policy_entity_set_current=True)
    p=permanent_attack_profile(18);results=[]
    def save(row):
        results.append(row);print(json.dumps(row),flush=True)
        (OUT/'troops-spells-progress.json').write_text(json.dumps(results,indent=2))
    with HostBionicService() as service:
        with HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
            for troop in p['army']:
                ident=troop['type_id']
                if ident in super_rules():continue  # Separately verified own and donated.
                plan=dict(army=[dict(type_id=ident,count=1)])
                if troop['siege']:
                    plan['army'].append(dict(type_id=4000000,count=1))
                    plan['reinforcements']=[dict(type_id=4000000,count=1)]
                env.reset(s,attack_options=p,army_plan=plan)
                kind='siege' if troop['siege'] else 'troop'
                batch=env.advance(8,[dict(kind=kind,data=ident,x=1,y=24)],endpoint_only=True)
                assert all(c['result']==0 for c in batch['commands']),batch['commands']
                state=env.policy_state();units=[r for r in state['entities'] if r['data']==ident and r.get('team')==0]
                assert units and all(r['level']==troop['level'] for r in units),(troop,units)
                observer=SpatialObserver(env.initial_scenario,p);observer.record(batch['commands'])
                released=None
                if troop['siege']:
                    env.advance(120,[],endpoint_only=True)
                    batch=env.advance(8,[dict(kind='unload',data=ident)],endpoint_only=True)
                    assert all(c['result']==0 for c in batch['commands']),batch['commands']
                    observer.record(batch['commands'])
                    after=observer.build(env.frame,env.policy_state())
                    assert not any(r['kind']=='siege' for r in after['resources']),after['resources']
                    for _ in range(12):
                        state=env.policy_state()
                        released=any(r['data']==4000000 and r.get('team')==0 for r in state['entities'])
                        if released or env.frame['ended']:break
                        env.advance(16,[],endpoint_only=True)
                    assert released,ident
                save(dict(kind=kind,type_id=ident,name=record('characters',ident)['name'],level=troop['level'],
                    native_spawn=True,castle_payload_released=released,passed=True))
            for spell in p['spells']:
                ident=spell['type_id'];name=record('spells',ident)['name']
                plan=dict(army=[dict(type_id=4000000,count=10)],spells=[dict(type_id=ident,count=1)])
                env.reset(s,attack_options=p,army_plan=plan)
                batch=env.advance(8,[dict(kind='troop',data=4000000,x=1,y=24)],endpoint_only=True)
                assert all(c['result']==0 for c in batch['commands'])
                friendly=name in ('Healing','Rage','Clone','Recall','Haste','Invisibility','Ice Block')
                x,y=(1,24) if friendly else (24,24)
                batch=env.advance(8,[dict(kind='spell',data=ident,x=x,y=y)],endpoint_only=True)
                assert all(c['result']==0 for c in batch['commands']),batch['commands']
                inventory=next(r for r in env.frame['inventory'] if r['data']==ident)
                assert inventory['count']==0,inventory
                env.advance(120,[],endpoint_only=True)
                SpatialObserver(env.initial_scenario,p).build(env.frame,env.policy_state())
                save(dict(kind='spell',type_id=ident,name=name,level=spell['level'],native_cast=True,inventory_consumed=True,passed=True))
    report=dict(passed=True,cases=len(results),scope='All regular troops, all siege deployments and payload release, all permanent spell casts and inventory consumption',results=results)
    (OUT/'troops-spells-report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(passed=True,cases=len(results))),flush=True)


if __name__=='__main__':main()
