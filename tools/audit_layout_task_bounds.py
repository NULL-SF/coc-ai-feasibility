"""Describe actual layout limits independently of filenames/categories.

Original challenge/NPC layouts can be native-compatible while outside ordinary
same-TH village limits. Tag actual count/level facts; do not exclude them or
claim that an unsolved map is impossible.
"""
import json
from pathlib import Path
from collections import Counter,defaultdict
from coc_battle import _legacy  # Register pinned native-data modules.
from defense_configuration import max_level,townhall_limits
from original_data_catalog import catalog
ROOT=Path('runs/attack-model-research-20261119-max')
def main():
 data=json.loads((ROOT/'catalog-max.json').read_text());metas=catalog('buildings');rows=[];baseline=json.loads((ROOT/'max-architecture-results.json').read_text());outcomes={r['layout_id']:r for r in baseline if r['variant']=='source-ppo'}
 for item in data['eligible']:
  th=item['entry']['townhall'];limits=townhall_limits(th);buildings=item['scenario']['layout']['buildings'];counts=Counter(b['data'] for b in buildings);facts=[];hall_levels=[b['lvl']+1 for b in buildings if b['data']==1000001]
  for ident,count in counts.items():
   meta=metas.get(ident)
   if meta is None:continue
   cap=1 if ident==1000001 else int(limits.get(meta['name'],'0') or 0)
   if count>cap:facts.append(dict(type_id=ident,name=meta['name'],kind='count_above_regular_th_limit',actual=count,regular_ceiling=cap))
   ceiling=th if ident==1000001 else max_level(meta,th)
   for level,n in Counter(b['lvl']+1 for b in buildings if b['data']==ident).items():
    if level>ceiling:facts.append(dict(type_id=ident,name=meta['name'],kind='level_above_regular_th_limit',actual=level,regular_ceiling=ceiling,count=n))
  e=outcomes.get(item['entry']['id']);rows.append(dict(layout_id=item['entry']['id'],split=item['split'],th=th,kind=item['entry']['kind'],actual_hall_levels=hall_levels,th_mismatch=hall_levels!=[th],outside_ordinary_count_or_level_limits=bool(facts),facts=facts,source_ppo_stars=e['stars'] if e else None,source_ppo_damage=e['damage'] if e else None))
 summary=[]
 for outside in (False,True):
  rr=[r for r in rows if r['split']=='validation' and r['outside_ordinary_count_or_level_limits']==outside];summary.append(dict(outside_ordinary_count_or_level_limits=outside,validation_maps=len(rr),three_star=sum(r['source_ppo_stars']==3 for r in rr),three_star_rate=sum(r['source_ppo_stars']==3 for r in rr)/len(rr) if rr else None))
 result=dict(scope='Descriptive native count/level check using pinned ordinary TH limits, not an impossibility proof or legality filter. Missing prerequisites/merge combinations/geometry and special mission conditions require separate review. Original layouts, splits and training coverage remain unchanged.',maps=len(rows),th_mismatches=sum(r['th_mismatch'] for r in rows),outside_ordinary_limits=sum(r['outside_ordinary_count_or_level_limits'] for r in rows),validation_strata=summary,rows=rows);(ROOT/'layout-task-bounds.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
