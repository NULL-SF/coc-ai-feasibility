"""Verify permanent attack content in owned, isolated original-engine battles."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle, SpatialObserver
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.host_bionic_service import HostBionicService
from original_layout_scene import serialize_original_avatar
from original_data_catalog import record, level_value
from offense_options import super_rules

OUT=ROOT/'runs/full-attack-coverage-20261122'


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    base,_=make_task();base.update(policy_input_encoding='typed-entities-v1',policy_entity_set_current=True)
    profile=permanent_attack_profile(18);results=[]
    def save(row):
        results.append(row)
        (OUT/'native-progress.json').write_text(json.dumps(results,indent=2))
        print(json.dumps(row),flush=True)
    def check_commands(batch):
        assert batch['commands'] and all(c['result']==0 for c in batch['commands']),batch['commands']
    with HostBionicService() as service:
        with HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
            for pet in profile['pets']:
                plan=dict(army=[dict(type_id=4000000,count=10)],heroes=[dict(type_id=28000000,count=1)],
                    equipment=[dict(hero_type_id=28000000,item_type_ids=[90000000,90000001])],
                    pets=[dict(hero_type_id=28000000,pet_type_id=pet['type_id'])])
                env.reset(base,attack_options=profile,army_plan=plan)
                avatar=serialize_original_avatar(env.runtime,env.env.attacker)
                assert avatar['pets']==[28000000,pet['type_id']],avatar['pets']
                assert next(x['cnt'] for x in avatar['pet_upgrades'] if x['id']==pet['type_id'])==pet['level']-1
                check_commands(env.advance(180,[dict(kind='hero',data=28000000,x=1,y=24)],endpoint_only=True))
                state=env.policy_state()
                expected={pet['type_id']}
                if pet['type_id']==73000004:expected.add(73000005)  # Phoenix deploys its egg first.
                units=[r for r in state['entities'] if r['data'] in expected and r.get('team')==0]
                assert units,dict(pet=pet,entities=state['entities'])
                assert all(r['level']==pet['level'] for r in units),units
                observation=SpatialObserver(env.initial_scenario,profile).build(env.frame,state)
                assert any(r['type_id'] in expected for r in observation['typed_entities']['entities'])
                save(dict(kind='pet',type_id=pet['type_id'],name=record('pets',pet['type_id'])['name'],
                    level=pet['level'],native_units=[dict(type_id=r['data'],level=r['level']) for r in units],passed=True))
            for source in ('own','donated'):
                group='army' if source=='own' else 'reinforcements'
                for troop in profile[group]:
                    if troop['type_id'] not in super_rules():continue
                    plan=dict(army=[dict(type_id=4000000,count=10)])
                    if source=='own':plan['army']=[dict(type_id=troop['type_id'],count=1)]
                    else:plan['reinforcements']=[dict(type_id=troop['type_id'],count=1)]
                    env.reset(base,attack_options=profile,army_plan=plan)
                    command=dict(kind='troop',data=troop['type_id'],x=1,y=24) if source=='own' else dict(kind='reinforcement',data=16000000,x=1,y=24)
                    check_commands(env.advance(8,[command],endpoint_only=True))
                    units=[]
                    for _ in range(24):
                        state=env.policy_state()
                        units=[r for r in state['entities'] if r['data']==troop['type_id'] and r.get('team')==0]
                        if units or env.frame['ended']:break
                        env.advance(8,[],endpoint_only=True)
                    if not units:
                        (OUT/'native-failed-case.json').write_text(json.dumps(dict(troop=troop,source=source,state=state,
                            avatar=serialize_original_avatar(env.runtime,env.env.attacker)),indent=2))
                    assert units and all(r['level']==troop['level'] for r in units),(troop,units)
                    SpatialObserver(env.initial_scenario,profile).build(env.frame,state)
                    save(dict(kind='super_troop',source=source,type_id=troop['type_id'],
                        name=record('characters',troop['type_id'])['name'],level=troop['level'],passed=True))
            for hero in profile['heroes']:
                ident=hero['type_id']
                from full_configuration import equipment_options
                equipment=equipment_options(18,dict(data=ident,level=hero['level'],name=record('heroes',ident)['name']))
                for mode in ([0,1] if level_value(record('heroes',ident),0,'HasAltMode','FALSE')=='TRUE' else [None]):
                    plan=dict(army=[dict(type_id=4000000,count=10)],heroes=[dict(type_id=ident,count=1)],
                        equipment=[dict(hero_type_id=ident,item_type_ids=[o['data'] for o in equipment[:2]])])
                    if mode is not None:plan['hero_modes']=[dict(hero_type_id=ident,mode=mode)]
                    env.reset(base,attack_options=profile,army_plan=plan)
                    check_commands(env.advance(180,[dict(kind='hero',data=ident,x=1,y=24)],endpoint_only=True))
                    state=env.policy_state();observer=SpatialObserver(env.initial_scenario,profile)
                    obs=observer.build(env.frame,state)
                    assert any(r['kind']=='ability' and r['type_id']==ident for r in obs['resources']),(ident,state)
                    check_commands(env.advance(8,[dict(kind='ability',data=ident)],endpoint_only=True))
                    if mode is not None:
                        avatar=serialize_original_avatar(env.runtime,env.env.attacker)
                        assert next(r['cnt'] for r in avatar['hero_modes'] if r['id']==ident)==mode
                    save(dict(kind='hero',type_id=ident,name=record('heroes',ident)['name'],
                        mode=mode,equipment=plan['equipment'][0]['item_type_ids'],ability_accepted=True,passed=True))
    report=dict(passed=True,engine_version='18.647.5',scope='All permanent pets, own/donated super troop types, all heroes and modes; original engine',results=results)
    (OUT/'native-report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(passed=True,cases=len(results))),flush=True)


if __name__=='__main__':main()
