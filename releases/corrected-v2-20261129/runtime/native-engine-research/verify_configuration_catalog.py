"""Exercise every offered configuration choice, capacity edges and defense modes."""
import json,itertools,time
from engine_runtime import OUT,ROOT
from full_configuration import SUPPORTED,choices
from defense_configuration import edit
from extended_scenario import validate_scenario

def run(start_th=1):
 source=json.loads((OUT/'th11-original-controls.json').read_text());checks=[];failures=[];counts={}
 if start_th>1:
  old=json.loads((ROOT/'android-runtime/configuration-audit/catalog.json').read_text());assert old['passed']
  counts={int(th):n for th,n in old['per_townhall'].items() if int(th)<start_th};checks=[None]*sum(counts.values())
 def check(name,fn):
  try:fn();checks.append(name)
  except Exception as e:failures.append({'case':name,'error':str(e)})
 def reject(fn):
  try:fn()
  except ValueError:return
  raise AssertionError('invalid configuration accepted')
 for th in [th for th in SUPPORTED if th>=start_th]:
  base=edit(source,{'op':'full_configuration','townhall':th})['scenario'];opts=choices(th);start=len(checks)
  def apply(sel):return edit(base,{'op':'full_configuration','selection':sel})['scenario']
  for group in ['army','spells']:
   for o in opts[group]:
    cap=opts['capacities']['own_siege' if o['siege'] else group];n=cap//o['space']
    if n:
     def valid(group=group,o=o,n=n):
      sel={group:[{'data':o['data'],'count':n}]}
      if group=='army' and o['siege']:sel[group].append({'data':4000000,'count':1})
      s=apply(sel);assert any(v['data']==o['data'] and v['count']==n and v['level']==o['level'] for v in s[group]);validate_scenario(s)
     check(f'{th}:{group}:{o["data"]}:max',valid)
    check(f'{th}:{group}:{o["data"]}:overflow',lambda group=group,o=o,n=n:reject(lambda:apply({group:[{'data':o['data'],'count':n+1}]})))
  for side in ['attacker','defender']:
   for o in opts['reinforcements']:
    cap=opts['capacities']['siege' if o['siege'] else 'troops'];n=cap//o['space'];key=side+'_reinforcements'
    if side=='defender' and o['siege']:
     check(f'{th}:defender:siege:{o["data"]}',lambda key=key,o=o:reject(lambda:apply({key:[{'id':o['data'],'cnt':1}]})));continue
    if n:
     def valid(key=key,o=o,n=n,side=side):
      s=apply({key:[{'id':o['data'],'cnt':n}]});assert s[side]['alliance_units']==[{'id':o['data'],'cnt':n,'lvl':o['level']-1}]
     check(f'{th}:{key}:{o["data"]}:max',valid)
    check(f'{th}:{key}:{o["data"]}:overflow',lambda key=key,o=o,n=n:reject(lambda:apply({key:[{'id':o['data'],'cnt':n+1}]})))
  for h in opts['heroes']:
   for eq in itertools.combinations(h['equipment'],2):
    ids=[e['data'] for e in eq]
    def valid(h=h,ids=ids):
     s=apply({'heroes':[{'data':h['data']}],'equipment':{str(h['data']):ids}});assert s['attacker']['character_item_equipped_slots']==[ids[0],0,ids[1],1]
    check(f'{th}:equipment:{h["data"]}:{ids}',valid)
  for assigned in itertools.combinations([h['data'] for h in opts['heroes']],opts['hero_slots']):
   def valid(assigned=assigned):
    s=apply({'defending_heroes':list(assigned)});assert [f['m_defendingHero_0'] for f in s['layout']['heroFlags']]==list(assigned)
   check(f'{th}:defending_heroes:{assigned}',valid)
  for o in edit(base,{'op':'full_configuration'})['constraints']['objects']:
   if o['mode_field']:
    for value in [False,True]:
     def valid(o=o,value=value):
      s=edit(base,{'op':'mode','group':o['group'],'object_id':o['id'],'field':o['mode_field'],'value':value})['scenario'];assert next(v for v in s['layout'][o['group']] if v['id']==o['id'])[o['mode_field']]==value
     check(f'{th}:mode:{o["id"]}:{value}',valid)
   if o['aim_step']:
    for angle in range(0,360,o['aim_step']):
     check(f'{th}:aim:{o["id"]}:{angle}',lambda o=o,angle=angle:edit(base,{'op':'mode','group':o['group'],'object_id':o['id'],'field':'aim_angle','value':angle}))
  for g in opts['guardians']:
   check(f'{th}:guardian:{g["data"]}',lambda g=g:apply({'guardian':g['data']}))
  counts[th]=len(checks)-start;print(json.dumps({'townhall':th,'checks':counts[th],'failures':len(failures)}),flush=True)
 out={'passed':not failures,'checks':len(checks),'reused_unchanged_townhalls':list(range(1,start_th)),'per_townhall':counts,'failures':failures,'scope':'Every offered inventory item at capacity and overflow, every equipment pair, defender hero combination, mode and direction; host configuration validation, not official-client combat equivalence'}
 (ROOT/'android-runtime/configuration-audit/catalog.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
 if failures:raise SystemExit(1)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--start',type=int,choices=SUPPORTED,default=1);run(parser.parse_args().start)
