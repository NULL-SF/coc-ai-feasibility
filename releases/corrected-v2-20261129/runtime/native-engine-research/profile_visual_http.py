import sys,json,time,urllib.request,threading,functools
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'native-engine-research'))
import serve_original_battle as m
from engine_runtime import OUT,ROOT
from probe_first_battle import SCENARIO
b=m.Battle();m.battle=b;server=None
try:
 case=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0];b.create(dict(case,layout=SCENARIO))
 original=b.advance
 def advance(v):
  started=time.perf_counter();result=original(v);result['server_seconds']=time.perf_counter()-started;return result
 b.advance=advance
 server=m.ThreadingHTTPServer(('127.0.0.1',8768),functools.partial(m.Handler,directory=str(ROOT/'visualization')))
 threading.Thread(target=server.serve_forever,daemon=True).start()
 results=[]
 for i in range(40):
  start=b.env.step_index;acts=[dict(a,offset=a['step']-start) for a in case['actions'] if start<=a['step']<start+2]
  req=urllib.request.Request('http://127.0.0.1:8768/api/advance',data=json.dumps({'steps':2,'actions':acts,'image':True}).encode(),headers={'Content-Type':'application/json'})
  t=time.perf_counter()
  with urllib.request.urlopen(req) as response:data=json.load(response)
  dt=time.perf_counter()-t
  row={'step':start,'client_seconds':dt,'server_seconds':data['server_seconds']};results.append(row);print(row,flush=True)
 Path('android-runtime/visual-http-profile.json').write_text(json.dumps(results,indent=2))
finally:
 if server:server.shutdown();server.server_close()
 b.stop()
