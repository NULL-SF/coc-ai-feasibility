"""Exercise pets under fire using the original engine and read-only observers."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.host_bionic_service import HostBionicService
from original_data_catalog import record
from engine_runtime import OUT as NATIVE_OUT

OUT=ROOT/'runs/full-attack-coverage-20261122'
TRACE=r'''
const b=Process.getModuleByName('libg.so').base;
let count={tick:0,combat:0,damage:0,petAttackUpdate:0};
for(const [key,off] of [['tick',0x102eb00],['combat',0xf96db0],['damage',0xf62080]])
 Interceptor.attach(b.add(off),{onEnter(){count[key]++;}});
Interceptor.attach(b.add(0xf4cbb0),{onEnter(a){try{
 const o=a[0].add(8).readPointer(),id=o.add(24).readPointer().add(24).readS32();
 if(id>=73000000&&id<74000000)count.petAttackUpdate++;
}catch(e){}}});
rpc.exports={counts(){return count;},clear(){for(const k of Object.keys(count))count[k]=0;}};
'''


def behavior_checks(evidence):
    by_pet={c['pet']:c for c in evidence}
    def hp(pet,step):
        frame=next(f for f in by_pet[pet]['samples'] if f['step']==step)
        return next((r.get('hp_raw',0) for r in frame['entities'] if r['data']==28000000),0)
    def spawned(pet,ident):
        return any(r['data']==ident for f in by_pet[pet]['samples'] for r in f['entities'])
    checks=dict(all_pets_execute_native_attack_updates=all(c['native_execution']['petAttackUpdate']>0 for c in evidence if c['pet']),
        unicorn_heals_damaged_hero=hp(73000003,240)>hp(None,240),
        phoenix_egg_and_death_protection=spawned(73000004,73000005) and hp(73000004,720)==1 and hp(None,720)==0,
        frosty_spawns_frostmites=spawned(73000009,4000096),
        sneezy_spawns_secondary_units=spawned(73000016,4000141),
        spirit_fox_changes_hero_targetability=hp(73000010,240)>hp(None,240))
    assert all(checks.values()),checks
    return checks


def main():
    profile=permanent_attack_profile(18)
    profile['heroes']=[dict(type_id=28000000,level=20,available_count=1)]
    profile['equipment']=[dict(type_id=i,level=1) for i in (90000000,90000001)]
    s,_=make_task();s['defender']=dict(town_hall_lvl=17)
    s['layout']['buildings']=[dict(id=500000000,data=1000001,lvl=17,x=35,y=35),
        dict(id=500000001,data=1000008,lvl=20,x=13,y=20),
        dict(id=500000002,data=1000008,lvl=20,x=13,y=25),
        dict(id=500000003,data=1000005,lvl=18,x=20,y=20),
        dict(id=500000004,data=1000005,lvl=18,x=25,y=25)]
    evidence=[];code=[]
    snapshot=(NATIVE_OUT/'libg-init-memory.bin').read_bytes()
    with HostBionicService() as service:
        with HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
            trace=None
            for pet in [None]+profile['pets']:
                plan=dict(army=[dict(type_id=4000000,count=1)],heroes=[dict(type_id=28000000,count=1)],
                    equipment=[dict(hero_type_id=28000000,item_type_ids=[90000000,90000001])])
                if pet:plan['pets']=[dict(hero_type_id=28000000,pet_type_id=pet['type_id'])]
                env.reset(s,attack_options=profile,army_plan=plan)
                if trace is None:
                    for name,off in [('tick',0x102eb00),('combat',0xf96db0),('damage',0xf62080),('attack',0xf4cbb0)]:
                        actual=bytes(env.runtime.mem_read(env.runtime.base+off,128))
                        expected=snapshot[off:off+128]
                        # The ordinary policy observer already attaches a read-only
                        # reveal listener to attack's prologue through Frida.
                        skip=32 if name=='attack' else 0
                        code.append(dict(name=name,offset=hex(off),matches_original=actual[skip:]==expected[skip:],
                            observer_prologue_bytes_excluded=skip,sha256=hashlib.sha256(actual[skip:]).hexdigest()))
                    assert all(r['matches_original'] for r in code),code
                    trace=env.runtime.session.create_script(TRACE);trace.load()
                trace.exports_sync.clear()
                samples=[]
                commands=[dict(kind='hero',data=28000000,x=6,y=24)]
                for _ in range(24):
                    if env.frame['ended']:break
                    batch=env.advance(80,commands,endpoint_only=True);commands=[]
                    assert all(c['result']==0 for c in batch['commands'])
                    state=env.policy_state()
                    samples.append(dict(step=env.frame['step'],damage=env.frame['destruction'],
                        entities=[{k:r[k] for k in ('id','data','kind','x_raw','y_raw','hp_raw','max_hp_raw','level') if k in r}
                                  for r in state['entities'] if r.get('team')==0],
                        enemy_hp=sum(r.get('hp_raw',0) for r in state['entities'] if r.get('team')==1)))
                counts=trace.exports_sync.counts()
                assert counts['tick']>0 and counts['combat']>0 and counts['damage']>0,counts
                positions={}
                for frame in samples:
                    for r in frame['entities']:
                        if r['data']//1000000==73:positions.setdefault(r['data'],set()).add((r['x_raw'],r['y_raw']))
                if pet:
                    assert positions,(pet,samples)
                    assert any(len(p)>1 for p in positions.values()),(pet,positions)
                row=dict(pet=pet['type_id'] if pet else None,name=record('pets',pet['type_id'])['name'] if pet else 'no pet control',
                    native_execution=counts,pet_positions={str(k):len(v) for k,v in positions.items()},samples=samples,passed=True)
                evidence.append(row)
                (OUT/'pet-behavior-progress.json').write_text(json.dumps(evidence,indent=2))
                print(json.dumps({k:v for k,v in row.items() if k!='samples'}),flush=True)
            trace.unload()
    report=dict(passed=True,engine='original APK 18.647.5 under Bionic',
        native_code=code,library_sha256=hashlib.sha256((ROOT/'apk-samples/extracted/international-18.647.5/lib/x86_64/libg.so').read_bytes()).hexdigest(),
        scope='All permanent pets under fire: original code bytes, movement, native combat/damage execution, and entity/HP traces',
        behavior_checks=behavior_checks(evidence),cases=evidence)
    (OUT/'pet-behavior-report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(passed=True,cases=len(evidence))),flush=True)


if __name__=='__main__':main()
