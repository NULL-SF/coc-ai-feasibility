"""Exercise spell/equipment recall and original recalled-group command 7654."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.host_bionic_service import HostBionicService
from original_data_catalog import record


def groups(env):
    r=env.runtime
    side=env.env.integer(env.env.level+0x420)
    manager=r.read64(env.env.level+0x68+8*side)
    result=[]
    for donated in (False,True):
        array=r.call(0xf14bf0,manager,int(donated))
        n=env.env.integer(array+12)
        assert 0<=n<=100
        data=r.read64(array)
        for i in range(n):
            group=r.read64(data+8*i)
            count=env.env.integer(group+12)
            assert 0<=count<=1000
            objects=r.read64(group)
            units=[]
            for j in range(count):
                unit=r.read64(objects+8*j)
                ident=env.env.integer(r.read64(unit+24)+24)
                units.append(dict(pointer=hex(unit),type_id=ident,
                                  recalled=bool(r.mem_read(unit+0x184,1)[0]),
                                  pending=bool(r.mem_read(unit+0x185,1)[0])))
            if units:result.append(dict(donated=donated,index=i,units=units))
    return result


def main():
    out=ROOT/'runs/recall-redeployment-20261122'
    out.mkdir(parents=True,exist_ok=True)
    scenario,_=make_task()
    p=permanent_attack_profile(18)
    prince=next(h for h in p['heroes'] if h['type_id']==28000006)
    gear=next(o for o in p['equipment'] if o['type_id']==90000061)
    candidates=[o for o in p['equipment'] if o['type_id'] in (90000042,90000043,90000045,90000046)]
    partner=next(o for o in candidates if record('character_items',o['type_id'])['name']=='Metal Pants') if any(record('character_items',o['type_id'])['name']=='Metal Pants' for o in candidates) else candidates[0]
    rows=[]
    with HostBionicService() as service:
        with HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
            for mode in ('spell','portal_equipment'):
                plan=dict(army=[dict(type_id=4000000,count=6)])
                if mode=='spell':plan['spells']=[dict(type_id=26000053,count=1)]
                else:
                    plan.update(heroes=[dict(type_id=prince['type_id'],count=1)],
                                equipment=[dict(hero_type_id=prince['type_id'],item_type_ids=[gear['type_id'],partner['type_id']])])
                env.reset(scenario,attack_options=p,army_plan=plan)
                env.advance(8,[],endpoint_only=True)
                actions=[dict(kind='troop',data=4000000,x=1,y=24) for _ in range(4)]
                if mode!='spell':actions.append(dict(kind='hero',data=prince['type_id'],x=1,y=24))
                deployed=env.advance(16,actions,endpoint_only=True)
                assert len(deployed['commands'])==len(actions) and all(c['result']==0 for c in deployed['commands'])
                if mode=='spell':
                    units=[u for u in env.policy_state()['entities'] if u['data']==4000000 and u.get('team')==0]
                    x=sum(u['x_raw'] for u in units)/len(units)/512
                    y=sum(u['y_raw'] for u in units)/len(units)/512
                    recalled=env.advance(80,[dict(kind='spell',data=26000053,x=x,y=y)],endpoint_only=True)
                else:recalled=env.advance(80,[dict(kind='ability',data=prince['type_id'])],endpoint_only=True)
                assert recalled['commands'] and all(c['result']==0 for c in recalled['commands'])
                pending=groups(env)
                assert pending,dict(mode=mode,state=env.policy_state())
                selected=pending[0]
                r=env.runtime
                slot=r.alloc(8)
                r.call(0xe02c60,slot,7654)
                command=r.read64(slot)
                value=dict(base=dict(t=env.env.integer(env.env.level+0x60)),
                           a=selected['donated'],i=selected['index'],x=512,y=20*512)
                r.call(0xe13fc0,command,r.parse_json(value))
                r.call(0xe06550,r.read64(env.env.mode+24),slot)
                batch=env.advance(1,[],endpoint_only=True)
                assert len(batch['commands'])==1 and batch['commands'][0]['command_type']==7654 and batch['commands'][0]['result']==0,batch['commands']
                remaining=groups(env)
                assert not any(g['donated']==selected['donated'] and g['index']==selected['index'] for g in remaining)
                for u in selected['units']:
                    pointer=int(u['pointer'],16)
                    # 0x184 records recall state; 0x185 distinguishes the
                    # redeployed state and is also used by native readiness.
                    assert r.mem_read(pointer+0x185,1)[0],u
                row=dict(mode=mode,passed=True,recalled_groups=pending,command=value,
                         command_results=batch['commands'],groups_after=remaining,
                         same_native_objects_redeployed=True)
                rows.append(row)
                (out/'progress.json').write_text(json.dumps(rows,indent=2)+'\n')
                print(json.dumps(dict(mode=mode,passed=True,groups=len(pending),redeployed_units=len(selected['units']))),flush=True)
    report=dict(passed=True,engine_version='18.647.5',results=rows,
                scope='Original Recall/Portal ability -> actual recalled objects -> original command 7654 -> same objects redeployed; policy adapter not yet implemented.')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
