"""Trigger original defensive CC/guardian and retain every tick through animation."""
import json,urllib.request,urllib.error
from pathlib import Path
from engine_runtime import ROOT
BASE='http://127.0.0.1:8766/api/'
def api(path,data=None):
 try:return json.load(urllib.request.urlopen(urllib.request.Request(BASE+path,json.dumps(data).encode() if data else None,{'Content-Type':'application/json'}),timeout=180))
 except urllib.error.HTTPError as e:raise RuntimeError(e.read().decode())

def run():
 s=api('scenario')['scenario'];checks=[]
 for guardian in [107000000,107000001,107000008]:
  s=api('configuration/edit',{'scenario':s,'operation':{'op':'full_configuration','townhall':18,'selection':{'guardian':guardian,'army':[{'data':4000000,'count':20}],'spells':[],'defender_reinforcements':[{'id':4000001,'cnt':20}]}}})['scenario']
  api('create',{'scenario':s,'view_only':True});max_defenders=0
  for i in range(30):
   v=api('advance',{'steps':16,'actions':[{'kind':'troop','data':4000000,'x':1,'y':4}] if i==0 else [],'view_only':True})
   if i==0:assert v['commands'][-1]['result']==0,v['commands'][-1]
   state=api('state');f=state['frame'];defenders=[o for o in f['entities'] if o['kind']==1 and o['village']==0 and o['data']==4000001]
   max_defenders=max(max_defenders,len(defenders))
   if i in (0,29):print(json.dumps({'guardian':guardian,'step':f['step'],'defender_archers':len(defenders)}),flush=True)
  assert max_defenders>0
  frames=api('export')['frames'];assert [f['step'] for f in frames]==list(range(481))
  checks.append({'guardian':guardian,'ticks':480,'max_defender_archers':max_defenders,'error':None})
 out={'passed':True,'guardians':checks,'all_ticks_retained':True}
 (ROOT/'android-runtime/th18-guardians-combat-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':run()
