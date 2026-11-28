"""Verify grid legality, native sides/levels and every supported battle command."""
import json
import math
import torch
from copy import deepcopy
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from coc_battle.profiles import attack_options_from_scenario
from coc_battle.spatial import SpatialObserver,native_actions
from original_data_catalog import catalog

def main(*,backend='android',host_service=None,out_path=None):
    out=Path(out_path) if out_path else ROOT/'android-runtime/spatial-audit';out.mkdir(exist_ok=True,parents=True)
    base=json.loads((ROOT/'android-runtime/input-levels-audit/mixed-scenario.json').read_text())
    siege=next(m['id'] for m in catalog('characters').values() if m['name']=='Wall Wrecker')
    spells=[m for m in catalog('spells').values() if m['name'] in ('Lightning','Rage')]
    print('SIEGE',siege,'SPELLS',[(m['id'],m['name']) for m in spells],flush=True)
    if not spells:raise RuntimeError('Missing spell fixture')
    base['actions']=[];base['army']=[dict(data=4000000,level=3,count=10),dict(data=siege,level=1,count=1)]
    base['spells']=[dict(data=m['id'],level=1,count=1) for m in spells]
    base['attacker']['alliance_units']=[dict(id=4000001,lvl=1,cnt=5)]
    base['attacker']['castle_used']=5
    results=[]
    from training.spatial_models import SpatialActorCritic
    model=SpatialActorCritic().cuda()
    with HeadlessBattle(backend=backend,host_service=host_service,policy_observer=True,reuse_runtime=True) as env:
        env.reset(base);observer=SpatialObserver(env.initial_scenario)
        before=env.policy_state();obs=observer.build(env.frame,before)
        # Read-only observations/masks cannot mutate native state.
        original=bytes(env.stepper.exports_sync.snapshot(*env._args(),env.frame['step']));again=env.policy_state();assert before==again
        assert original==bytes(env.stepper.exports_sync.snapshot(*env._args(),env.frame['step']))
        hidden={o['id'] for o in base['layout']['buildings'] if o['data']==1000019}
        env.advance(8,[]);idle=env.policy_state()
        assert not any(o['id'] in hidden and o['revealed'] for o in idle['entities']), 'Hidden Tesla revealed during idle'
        def act(kind,ident=None,cell=None,count_index=0):
            state=env.policy_state();ob=observer.build(env.frame,state)
            choices=[(i,r) for i,r in enumerate(ob['resources']) if r['kind']==kind and (ident is None or r['type_id']==ident)]
            if not choices:raise AssertionError('No candidate: '+kind+'; available '+str([(r['kind'],r['type_id']) for r in ob['resources']]))
            i,r=choices[0];a=dict(resource=i,count_index=count_index)
            if r['spatial']:
                import numpy as np
                allowed=np.flatnonzero(r['position_mask'])
                target=24*48+1 if cell is None else cell
                a['cell']=int(min(allowed,key=lambda c:abs(c%48-target%48)+abs(c//48-target//48)))
            with torch.no_grad():
                logp,value,entropy,_=model.evaluate(ob,a)
                assert all(math.isfinite(float(x)) for x in (logp,value,entropy))
            actions=native_actions(ob,a);batch=env.advance(8,actions);observer.record(batch['commands'],dict(kind=kind,**a))
            result=dict(kind=kind,commands=batch['commands'],step=env.frame['step'])
            results.append(result);print('ACTION',result,flush=True)
            assert len(batch['commands'])==len(actions)
            assert all(c['result']==0 for c in batch['commands']),result
            return env.policy_state()
        after=act('troop',4000000,count_index=2)
        units=[o for o in after['entities'] if o['data']==4000000 and o.get('team')==0]
        assert len(units)==4 and all(o['level']==3 for o in units)
        for m in spells:act('spell',m['id'],24*48+24)
        after=act('hero');hero=next(o for o in after['entities'] if o['data']==28000000 and o.get('team')==0)
        assert hero['level']==base['heroes'][0]['level']
        print('HERO',hero,flush=True)
        act('ability');act('siege',siege);act('unload',siege);act('wait')
        assert not any(r['kind']=='reinforcement' for r in observer.build(env.frame,env.policy_state())['resources'])
        env.reset(base);observer=SpatialObserver(env.initial_scenario)
        act('reinforcement');act('wait')
        # Native siege selector indexes the current donated siege slots, not all troops.
        donated=deepcopy(base);donated['attacker']['alliance_units']=[dict(id=4000051,cnt=1,lvl=0),dict(id=4000052,cnt=1,lvl=0),dict(id=4000001,cnt=5,lvl=1)]
        donated['attacker']['castle_used_sm']=2
        env.reset(donated);observer=SpatialObserver(env.initial_scenario)
        ob=observer.build(env.frame,env.policy_state())
        selected=next(r for r in ob['resources'] if r['kind']=='siege' and r.get('source')=='donated' and r['type_id']==4000052)
        assert selected['slot']==1,selected
        act('siege',4000052)
        final=observer.build(env.frame,env.policy_state())
        # Count every physical unit independently even at identical cell locations.
        units=[r for r in final['entities'] if r['category']=='unit' and r['team']==0 and (r['hp'] is None or r['hp']>0)]
        assert final['grid'][7].sum()==len(units)
        report=dict(passed=True,results=results,read_only_state_verified=True,initial_hidden_tesla_filtered=True,
                    own_unit_native_level_and_team=True,overlap_count=int(final['grid'][7].sum()),
                    grid_shape=list(final['grid'].shape),entities=len(final['entities']),availability=final['availability'])
        (out/'all-actions.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
