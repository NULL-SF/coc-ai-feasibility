"""Load every pinned TH, inspect actual native serializers and tick each scene."""
import argparse,json,time,urllib.request
from collections import Counter
from engine_runtime import ROOT
from full_configuration import SUPPORTED,choices
from defense_configuration import edit
BASE='http://127.0.0.1:8766/api/'

def api(path,value=None):
 request=urllib.request.Request(BASE+path,json.dumps(value).encode() if value is not None else None,{'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(request,timeout=180))

def run(start=1):
 deadline=time.monotonic()+180
 while True:
  try:
   if not api('progress').get('active'):break
  except urllib.error.URLError:pass
  if time.monotonic()>deadline:raise RuntimeError('Service startup timed out')
  time.sleep(.5)
 source=api('scenario')['scenario'];checks=[]
 if start>1:
  previous=json.loads((ROOT/'android-runtime/all-townhalls-native-verification.json').read_text())
  checks=[row for row in previous.get('completed',previous.get('townhalls',[])) if row['townhall']<start]
  assert [r['townhall'] for r in checks]==list(range(1,start))
 for th in [th for th in SUPPORTED if th>=start]:
  opts=choices(th)
  selection={'army':[{'data':4000000,'count':min(20,opts['capacities']['army'])}],
             'spells':[{'data':opts['spells'][0]['data'],'count':1}] if opts['spells'] else [],
             'defender_reinforcements':[{'id':4000001,'cnt':min(10,opts['capacities']['troops'])}] if opts['capacities']['troops'] else []}
  if opts['capacities']['own_siege']:
   selection['army'].append({'data':next(o['data'] for o in opts['army'] if o['siege']),'count':1})
  s=edit(source,{'op':'full_configuration','townhall':th,'selection':selection})['scenario']
  state=api('create',{'scenario':s,'view_only':True})
  assert state['error'] is None,state
  native=api('configuration/native')
  expected=Counter((o['data'],o['lvl']) for g in ['buildings','traps'] for o in s['layout'][g])
  actual=Counter((o['data'],o['lvl']) for g in ['buildings','traps'] for o in native['village'].get(g,[]))
  assert actual==expected,(th,expected-actual,actual-expected)
  byid={o['id']:o for o in native['village']['buildings']}
  for obj in s['layout']['buildings']:
   for key in ['minilvl','wp_lvl']:
    if key in obj:assert byid[obj['id']].get(key)==obj[key],(th,key,obj,byid[obj['id']])
  if 'guardian_manager' in s['layout']:
   assert native['village']['guardian_manager']==s['layout']['guardian_manager'],(th,native['village']['guardian_manager'])
  assert native['defender']['alliance_units']==s['defender']['alliance_units'],(th,native['defender']['alliance_units'])
  inventory=api('state')['frame']['inventory']
  expected_inventory={o['data']:(o['count'],o['level']) for g in ['army','spells','heroes'] for o in s[g]}
  observed={o['data']:(o['count'],o['level']) for o in inventory}
  for ident,values in expected_inventory.items():
   if ident//1000000==28:assert observed[ident][1]==values[1],(th,ident,values,observed[ident])
   else:assert observed[ident]==values,(th,ident,values,observed[ident])
  actions=[{'kind':'troop','data':4000000,'x':1,'y':24}]
  if s['heroes']:actions.append({'kind':'hero','data':s['heroes'][0]['data'],'x':1,'y':20})
  if s['spells']:actions.append({'kind':'spell','data':s['spells'][0]['data'],'x':12,'y':12})
  advanced=api('advance',{'steps':4,'actions':actions,'view_only':True});assert advanced['error'] is None,advanced
  assert all(c['result']==0 for c in advanced['commands'][-len(actions):]),(th,advanced['commands'])
  item={'townhall':th,'buildings':len(native['village']['buildings']),'traps':len(native['village']['traps']),
        'native_mini_levels':sum('minilvl' in o for o in native['village']['buildings']),
        'army_spells_native_inventory_exact':True,'defender_reinforcements_native_exact':True,'ticks':4,'native_commands_accepted':len(actions)}
  checks.append(item);print(json.dumps(item),flush=True)
  (ROOT/'android-runtime/all-townhalls-native-verification.json').write_text(json.dumps({'passed':False,'completed':checks},indent=2)+'\n')
 out={'passed':True,'townhalls':checks,'official_full_equivalence_verified':False}
 (ROOT/'android-runtime/all-townhalls-native-verification.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({'passed':True,'native_townhalls':len(checks)}),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--start',type=int,default=1);run(parser.parse_args().start)
