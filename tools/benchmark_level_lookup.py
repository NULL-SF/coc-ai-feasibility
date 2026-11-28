"""Check a reverse metadata lookup candidate against pinned CSV inheritance."""
import time,json,statistics
from pathlib import Path
from coc_battle import HeadlessBattle
from original_data_catalog import catalog,level_value

def reverse_value(item,level,key,default=''):
    for row in reversed(item['rows'][:level+1]):
        value=row.get(key,'')
        if value!='':return value
    return default
calls=[];count=0
for table in ('buildings','characters','heroes','spells','traps','obstacles'):
 for meta in catalog(table).values():
  fields=set().union(*(row.keys() for row in meta['rows']))
  for key in sorted(fields):
   for level in range(-2,len(meta['rows'])+2):
    for default in ('','DEFAULT'):
     assert reverse_value(meta,level,key,default)==level_value(meta,level,key,default)
     count+=1
  for level in range(len(meta['rows'])):
   for key in ('Width','Height','Hitpoints','TownHallLevel','AttackRange','Radius','Speed','Hidden'):
    calls.append((meta,level,key,''))
measure={False:[],True:[]}
for mode in (False,True,True,False):
 fn=reverse_value if mode else level_value;t=time.perf_counter()
 for args in calls:fn(*args)
 measure[mode].append(time.perf_counter()-t)
result=dict(timestamp=time.time(),equivalence_checks=count,timing_calls=len(calls),seconds=measure,speedup=statistics.mean(measure[False])/statistics.mean(measure[True]),scope='Pinned CSV inheritance equivalence and query microbenchmark; not end-to-end throughput.',production_modified=False)
result['accepted']=result['speedup']>1.05
Path('runs/layout-exploration-20261116/reverse-level-lookup-candidate.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
