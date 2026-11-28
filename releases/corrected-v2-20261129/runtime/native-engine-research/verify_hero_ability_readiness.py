"""Pin Minion Prince native early rejection and later ability acceptance."""
import json,urllib.request
from engine_runtime import ROOT,OUT
from defense_configuration import edit
BASE='http://127.0.0.1:8766/api/'
def api(path,data=None):
 req=urllib.request.Request(BASE+path,data=json.dumps(data).encode() if data is not None else None,headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req,timeout=180))
def run():
 source=json.loads((OUT/'th11-original-controls.json').read_text());s=edit(source,{'op':'full_configuration','townhall':18,'selection':{'army':[{'data':4000000,'count':20},{'data':4000051,'count':1}],'spells':[{'data':26000000,'count':1}],'heroes':[{'data':28000006}],'equipment':{'28000006':[90000042,90000043]},'defender_reinforcements':[{'id':4000001,'cnt':10}]}})['scenario'];api('create',{'scenario':s,'view_only':True})
 first=api('advance',{'steps':8,'actions':[{'kind':'hero','data':28000006,'x':1,'y':24,'offset':0},{'kind':'ability','data':28000006,'offset':2}],'view_only':True});assert [c['result'] for c in first['commands']]==[0,-5],first['commands']
 api('advance',{'steps':60,'view_only':True});last=api('advance',{'steps':1,'actions':[{'kind':'ability','data':28000006}],'view_only':True});assert last['commands'][-1]['result']==0,last['commands']
 out={'passed':True,'equipment':[90000042,90000043],'commands':last['commands'],'all_ticks_retained':len(api('export')['frames'])==70,'scope':'Native command readiness for this fixed scenario; no host override; exact unlock tick not inferred','original_entries':['0xe2b350','0xe2b410']};assert out['all_ticks_retained'];(ROOT/'android-runtime/configuration-audit/hero-readiness.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':run()
