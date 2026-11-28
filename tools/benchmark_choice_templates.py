"""Pinned metadata template equality and native reset ABBA benchmark."""
import hashlib,json,random,statistics,time
from copy import deepcopy
from pathlib import Path
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record
from training.layout_exploration import random_full_plan
import full_configuration as full
import coc_battle.profiles as profiles
import level_configuration as level

def main():
    root=Path('runs/layout-exploration-20261116');expected={th:full._uncached_choices(th) for th in range(1,19)}
    for th in range(1,19):
        assert full.choices(th)==expected[th]
        changed=full.choices(th);changed['army'].clear();changed['capacities']['army']=-1
        assert full.choices(th)==expected[th]
    cached=full.choices;uncached=full._uncached_choices
    # Replace imported aliases as well; no training process is touched.
    import sys
    aliases=[(m,k) for m in list(sys.modules.values()) if m is not None for k,v in list(vars(m).items()) if v is cached]
    catalog=json.loads((root/'catalog.json').read_text());cases=[]
    for i,th in enumerate((6,14,18)):
        row=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th)
        s,p=task_from_record(row,85100+i);plan=random_full_plan(s,p,random.Random(85100+i));cases.append((s,p,plan))
    runs=[];reference=None
    try:
        with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
            env.reset(cases[0][0],attack_options=cases[0][1],army_plan=cases[0][2])
            for mode in (False,True,True,False):
                for m,k in aliases:setattr(m,k,cached if mode else uncached)
                times=[];signatures=[]
                for s,p,plan in cases:
                    begin=time.perf_counter();env.reset(s,attack_options=p,army_plan=plan);times.append(time.perf_counter()-begin)
                    signatures.append(deepcopy(dict(frame=env.frame,state=env.policy_state())))
                if reference is None:reference=signatures
                else:assert reference==signatures,'Template cache changed native reset or observation'
                runs.append(dict(cached=mode,seconds=sum(times),case_seconds=times));print(json.dumps(runs[-1]),flush=True)
    finally:
        for m,k in aliases:setattr(m,k,cached)
    speedup=statistics.mean(r['seconds'] for r in runs if not r['cached'])/statistics.mean(r['seconds'] for r in runs if r['cached'])
    result=dict(timestamp=time.time(),passed=True,accepted=speedup>1.03,all_18_townhalls_equal=True,mutable_results_isolated=True,native_reset_observations_equal=True,native_cases=3,repeats=runs,speedup=speedup,scope='Same host native environment, three fixed train layouts and identical actual attack profiles/plans, ABBA; measures reset only, not whole training.',source_sha256=hashlib.sha256(Path(full.__file__).read_bytes()).hexdigest())
    (root/'choice-template-cache-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
