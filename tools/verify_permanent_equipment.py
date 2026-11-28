"""Exercise every permanent equipment item with its compatible native hero."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.host_bionic_service import HostBionicService
from original_data_catalog import record
from full_configuration import equipment_options
from original_layout_scene import serialize_original_avatar

OUT=ROOT/'runs/full-attack-coverage-20261122'
TRACE=r'''
const b=Process.getModuleByName('libg.so').base;let events=[];
Interceptor.attach(b.add(0xe2b410),{onEnter(a){this.id=a[0].add(24).readPointer().add(24).readS32();},
 onLeave(v){events.push({hero:this.id,succeeded:!!v.toInt32()});}});
rpc.exports={take(){const result=events;events=[];return result;}};
'''


def main():
    p=permanent_attack_profile(18);s,_=make_task();results=[]
    with HostBionicService() as service:
        with HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True,max_resident_episodes=96) as env:
            trace=None
            for item in p['equipment']:
                owner=next(h for h in p['heroes'] if item['type_id'] in {o['data'] for o in equipment_options(18,dict(data=h['type_id'],level=h['level'],name=record('heroes',h['type_id'])['name']))})
                compatible=equipment_options(18,dict(data=owner['type_id'],level=owner['level'],name=record('heroes',owner['type_id'])['name']))
                companion=next(o['data'] for o in compatible if o['data']!=item['type_id'])
                plan=dict(army=[dict(type_id=4000000,count=10)],heroes=[dict(type_id=owner['type_id'],count=1)],
                    equipment=[dict(hero_type_id=owner['type_id'],item_type_ids=[item['type_id'],companion])])
                env.reset(s,attack_options=p,army_plan=plan)
                if trace is None:
                    trace=env.runtime.session.create_script(TRACE);trace.load()
                trace.exports_sync.take()
                avatar=serialize_original_avatar(env.runtime,env.env.attacker)
                equipped={r['f']:r['s'] for r in avatar['character_item_equipped_characters']}
                assert equipped[item['type_id']]==owner['type_id']
                batch=env.advance(180,[dict(kind='hero',data=owner['type_id'],x=1,y=24)],endpoint_only=True)
                assert all(c['result']==0 for c in batch['commands']),batch
                batch=env.advance(120,[dict(kind='ability',data=owner['type_id'])],endpoint_only=True)
                assert all(c['result']==0 for c in batch['commands']),batch
                events=trace.exports_sync.take()
                assert any(e['hero']==owner['type_id'] and e['succeeded'] for e in events),events
                row=dict(type_id=item['type_id'],name=record('character_items',item['type_id'])['name'],level=item['level'],
                    hero=owner['type_id'],companion=companion,native_ability_succeeded=True,passed=True)
                results.append(row);print(json.dumps(row),flush=True)
                (OUT/'equipment-progress.json').write_text(json.dumps(results,indent=2))
            trace.unload()
    report=dict(passed=True,cases=len(results),scope='Every permanent equipment item: native binding and successful original hero ability path',results=results)
    (OUT/'equipment-report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(passed=True,cases=len(results))),flush=True)


if __name__=='__main__':main()
