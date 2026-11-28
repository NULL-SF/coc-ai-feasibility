"""Actual HTTP configuration acceptance/rejection and draft isolation."""
import json,urllib.request,urllib.error
from copy import deepcopy
from engine_runtime import ROOT
BASE='http://127.0.0.1:8766/api/'
def request(path,data=None):
 req=urllib.request.Request(BASE+path,data=json.dumps(data).encode() if data is not None else None,headers={'Content-Type':'application/json'})
 try:r=urllib.request.urlopen(req,timeout=180)
 except urllib.error.HTTPError as e:r=e
 return r.status,json.load(r)
def run():
 code,before=request('scenario');assert code==200;original=before['scenario'];code,value=request('configuration/edit',{'scenario':original,'operation':{'op':'full_configuration','townhall':11}});assert code==200,value;s=value['scenario'];rows=[]
 def post(name,path,payload,expected):
  code,body=request(path,payload);assert code==expected,(name,code,body);assert ('error' in body)==(expected!=200),(name,body);rows.append({'case':name,'http':code})
 for key,selection in [('unknown',{'trooops':[]}),('bad_type',[]),('guardian_low',{'guardian':107000000}),('overflow',{'army':[{'data':4000000,'count':261}]}),('defense_siege',{'defender_reinforcements':[{'id':4000051,'cnt':1}]}),('malformed_row',{'army':[None]}),('bad_equipment',{'equipment':{'999':[]}}),('duplicate',{'army':[{'data':4000000,'count':1},{'data':4000000,'count':1}]}),('empty_army',{'army':[]})]:
  post(key,'configuration/edit',{'scenario':s,'operation':{'op':'full_configuration','selection':selection}},400)
 for bad in [0,19,True,'11',11.5]:post('townhall_'+str(bad),'configuration/edit',{'scenario':s,'operation':{'op':'full_configuration','townhall':bad}},400)
 for side in ['attacker','defender']:
  for field in ['hero_states','unit_upgrades','spell_upgrades']:
   a=deepcopy(s)
   if field=='hero_states':a[side][field][0]['cnt']=0
   else:a[side][field]=[{'id':4000000 if field=='unit_upgrades' else 26000000,'cnt':0}]
   for path in ['configuration/check','create','editor/create']:post(side+'_'+field+'_'+path,path,{'scenario':a,'view_only':True},400)
 for th in range(1,19):
  code,r=request('configuration/edit',{'scenario':s,'operation':{'op':'full_configuration','townhall':th}});assert code==200,r
  post('check_th'+str(th),'configuration/check',{'scenario':r['scenario']},200)
 assert request('scenario')[1]['scenario']==original,'draft/check/rejected create changed live battle'
 out={'passed':True,'checks':rows,'live_battle_unchanged':True};(ROOT/'android-runtime/configuration-audit/http.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'passed':True,'http_checks':len(rows),'live_battle_unchanged':True}),flush=True)
if __name__=='__main__':run()
