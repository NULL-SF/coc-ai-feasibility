"""Audit cached draft observations against complete rebuilds on original layouts."""
import json,random,time
from pathlib import Path
import numpy as np
from training.layout_tasks import task_from_record
from training.spatial_draft import DraftBuilder

def main():
    root=Path('runs/layout-exploration-20261116');catalog=json.loads((root/'catalog.json').read_text());rng=random.Random(917)
    cases=[]
    for th in range(1,19):cases.extend([r for r in catalog['eligible'] if r['entry']['townhall']==th][:2])
    endpoints=0;cached_seconds=0.;reference_seconds=0.;gear=0
    for index,row in enumerate(cases):
        s,p=task_from_record(row,94000+index);cached=DraftBuilder(s,p);reference=DraftBuilder(s,p,cache_observation=False)
        previous=None;frozen=None
        for step in range(40):
            start=time.perf_counter();a=cached.observation();cached_seconds+=time.perf_counter()-start
            start=time.perf_counter();b=reference.observation();reference_seconds+=time.perf_counter()-start
            for key in ('grid','global'):np.testing.assert_array_equal(a[key],b[key])
            assert {k:v for k,v in a.items() if k not in ('grid','global')}=={k:v for k,v in b.items() if k not in ('grid','global')}
            if previous is not None:
                assert previous['items']==frozen[0];np.testing.assert_array_equal(previous['global'],frozen[1])
            from copy import deepcopy
            previous=a;frozen=(deepcopy(a['items']),a['global'].copy());endpoints+=1
            candidates=[i for i,r in enumerate(a['resources']) if r['draft_group']=='heroes']
            if not candidates:candidates=[i for i,r in enumerate(a['resources']) if r['draft_group']!='finish']
            if not candidates:candidates=list(range(len(a['resources'])))
            ri=rng.choice(candidates);resource=a['resources'][ri];gear+=resource['draft_group']=='equipment'
            ci=rng.choice([i for i,v in enumerate(resource['count_mask']) if v]);action=dict(resource=ri,count_index=ci)
            cached.apply(a,action);reference.apply(b,action)
            if cached.done:break
    assert gear>0
    result=dict(passed=True,cases=len(cases),identical_observations=endpoints,equipment_decisions=gear,cached_seconds=cached_seconds,reference_seconds=reference_seconds,speedup=reference_seconds/cached_seconds,previous_observations_unchanged=True)
    (root/'cached-draft-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
