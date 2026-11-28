"""Regression for batched original ticks/commands and JPEG transport. Run from project root."""
import urllib.request,urllib.error,json,time,gzip,io,sys,statistics
from pathlib import Path
from PIL import Image,ImageChops,ImageStat
root=Path.cwd();out=root/'native-engine-research/international-18.647.5'
def api(path,data=None):
 req=urllib.request.Request('http://127.0.0.1:8766/api/'+path,data=json.dumps(data).encode() if data is not None else None,headers={'Content-Type':'application/json'})
 try:return json.load(urllib.request.urlopen(req,timeout=120))
 except urllib.error.HTTPError as e:raise RuntimeError(e.read().decode())
for _ in range(75):
 try:api('state');break
 except Exception:time.sleep(1)
manifest=json.loads((out/'matrix/manifest.json').read_text());cases=manifest['cases'];results=[]
# Keep historical validation reports immutable; write this optimization's own report.
for ident in ['baseline','position-fractional','troop-4000001-level-5','spell-26000002-level-3','wall-jump','reject-out-of-bounds']:
 case=next(c for c in cases if c['id']==ident)
 if ident!='baseline':
  scenario=dict(case)
  if 'layout' not in scenario:scenario['layout']=__import__('probe_first_battle').SCENARIO
  api('create',{'scenario':scenario})
 reference=json.load(gzip.open(out/f'android-{ident}-comparison.json.gz'))['frames']
 state=api('state');assert state['frame']['step']==0
 times=[]
 while state['frame']['step']<len(reference)-1 and not state['frame']['ended']:
  start=state['frame']['step'];steps=min(2 if start<80 else 120,len(reference)-1-start)
  actions=[dict(a,offset=a['step']-start) for a in case['actions'] if start<=a['step']<start+steps]
  t=time.perf_counter();state=api('advance',{'steps':steps,'actions':actions,'image':True});dt=time.perf_counter()-t
  if steps==2:times.append(dt)
 actual=api('export');assert actual['frames']==reference,(ident,'frame mismatch')
 result={'id':ident,'all_frames_equal':True,'frames':len(reference),'median_2tick_seconds':statistics.median(times),'p95_2tick_seconds':sorted(times)[int(len(times)*.95)],'commands':len(actual['commands'])}
 results.append(result);print(json.dumps(result),flush=True)
 (root/'android-runtime/visual-optimization-validation.json').write_text(json.dumps(results,indent=2))
