"""Every offered TH18 troop, spell, siege, hero and CC type in original engine."""
import json,urllib.request
from engine_runtime import ROOT
from full_configuration import choices
from defense_configuration import edit
BASE='http://127.0.0.1:8766/api/'
def api(path,data=None):
 req=urllib.request.Request(BASE+path,data=json.dumps(data).encode() if data is not None else None,headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req,timeout=180))
def batches(options,cap):
 out=[];batch=[];used=0
 for o in options:
  if used+o['space']>cap:
   if batch:out.append(batch)
   batch=[];used=0
  assert o['space']<=cap,o
  batch.append(o);used+=o['space']
 if batch:out.append(batch)
 return out
def run():
 source=api('scenario')['scenario'];opts=choices(18);checks=[]
 def exercise(name,selection,actions=None):
  s=edit(source,{'op':'full_configuration','townhall':18,'selection':selection})['scenario'];state=api('create',{'scenario':s,'view_only':True});assert not state['error'],state
  n=api('configuration/native');inv={o['data']:o for o in state['frame']['inventory']}
  for group in ['army','spells','heroes']:
   for o in s[group]:assert inv[o['data']]['level']==o['level'] and (group=='heroes' or inv[o['data']]['count']==o['count']),(name,group,o,inv)
  for side in ['attacker','defender']:assert n[side]['alliance_units']==s[side]['alliance_units'],(name,side,n[side]['alliance_units'])
  if actions:
   state=api('advance',{'steps':max(a.get('offset',i*2) for i,a in enumerate(actions))+4,'actions':[dict(a,offset=a.get('offset',i*2)) for i,a in enumerate(actions)],'view_only':True});assert not state['error'],state
   assert len(state['commands'])==len(actions),(name,state['commands'])
   assert all(c['result']==0 for c in state['commands']),(name,state['commands'])
   journal=api('export');assert len(journal['frames'])==state['frame']['step']+1
  checks.append({'case':name,'selection':selection,'native_commands':len(actions or [])});(ROOT/'android-runtime/configuration-audit/native-catalog.json').write_text(json.dumps({'passed':False,'completed':checks},indent=2)+'\n');print(name,'passed',flush=True)
 for group in ['army','spells']:
  normal=[o for o in opts[group] if not o['siege']]
  for i,items in enumerate(batches(normal,opts['capacities'][group])):
   selection={group:[{'data':o['data'],'count':1} for o in items]}
   actions=[{'kind':'troop' if group=='army' else 'spell','data':o['data'],'x':1 if group=='army' else 10,'y':12+(j%6)*3} for j,o in enumerate(items)]
   exercise(group+str(i),selection,actions)
 for o in [o for o in opts['army'] if o['siege']]:
  exercise('siege'+str(o['data']),{'army':[{'data':4000000,'count':1},{'data':o['data'],'count':1}]},[{'kind':'siege','data':o['data'],'x':1,'y':24}])
 for h in opts['heroes']:
  exercise('hero'+str(h['data']),{'heroes':[{'data':h['data']}]},[{'kind':'hero','data':h['data'],'x':1,'y':24},{'kind':'ability','data':h['data'],'x':0,'y':0,'offset':60}])
 for i,items in enumerate(batches([o for o in opts['reinforcements'] if not o['siege']],opts['capacities']['troops'])):
  rows=[{'id':o['data'],'cnt':1} for o in items]
  exercise('reinforcements'+str(i),{'attacker_reinforcements':rows,'defender_reinforcements':rows},[{'kind':'reinforcement','data':16000000,'x':1,'y':24}])
 for o in [o for o in opts['reinforcements'] if o['siege']]:
  exercise('donated_siege'+str(o['data']),{'attacker_reinforcements':[{'id':o['data'],'cnt':1}]},[{'kind':'siege','data':o['data'],'source':'donated','slot':0,'x':1,'y':24}])
 out={'passed':True,'checks':checks,'troop_types':len([o for o in opts['army'] if not o['siege']]),'siege_types':len([o for o in opts['army'] if o['siege']]),'spell_types':len(opts['spells']),'hero_types':len(opts['heroes']),'reinforcement_types':len(opts['reinforcements']),'scope':'Original inventory/CC serializers and command acceptance; not exhaustive mechanics/animation equivalence'}
 (ROOT/'android-runtime/configuration-audit/native-catalog.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='checks'}),flush=True)
if __name__=='__main__':run()
