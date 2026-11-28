"""Probe original isolated MovieClip creation before any native battle tick."""
import json,time,struct
from engine_runtime import ROOT,OUT
from serve_original_battle import Battle
from probe_first_battle import SCENARIO
from original_scene_resources import preload_swf
from probe_original_movieclip import DRAW
b=Battle();report={'warm':[],'steps':[]}
try:
 case=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0];b.create(dict(case,layout=SCENARIO));r=b.runtime
 script=r.session.create_script(DRAW);script.load()
 for path in ['sc/vfx_character.sc','sc/vfx_env.sc']:
  swf=preload_swf(r,path)
  src="""rpc.exports={names(address){let swf=ptr(address),node=swf.add(0x108).readPointer(),names=[];for(let i=0;!node.isNull()&&i<2000;i++){const s=node.add(16),long=!!(s.readU8()&1),n=long?s.add(8).readU64().toNumber():s.readU8()>>1;if(n>500)throw Error('Bad string length');names.push((long?s.add(16).readPointer():s.add(1)).readUtf8String(n));node=node.readPointer();}return names;}}"""
  enum=r.session.create_script(src);enum.load();names=enum.exports_sync.names(hex(swf));enum.unload();report[path]=names
 swf=preload_swf(r,'sc/chr_barbarian.sc')
 for name in ['barbarian1_idle1_1','barbarian1_run_1','barbarian1_attack1_1']:
  t=time.perf_counter();clip=r.call(0x1109640,swf,r.put(name.encode()+b'\0'),0);ctor=time.perf_counter()-t;assert clip
  t=time.perf_counter();r.call(0x10d9720,clip,0);seek=time.perf_counter()-t
  t=time.perf_counter();draw=script.exports_sync.draw(hex(clip),0.0);dt=time.perf_counter()-t
  if draw.get('error'):raise RuntimeError(draw)
  report['warm'].append({'name':name,'ctor':ctor,'goto':seek,'draw':dt});print(report['warm'][-1],flush=True)
 for step in range(0,80,2):
  actions=[{'kind':'troop','data':4000000,'x':16,'y':24,'offset':0}] if step%4==0 else []
  t=time.perf_counter();b.advance({'steps':2,'actions':actions});dt=time.perf_counter()-t
  report['steps'].append({'step':step,'seconds':dt})
  if dt>.15:print('SLOW',step,dt,flush=True)
 (ROOT/'android-runtime/visual-prewarm-probe.json').write_text(json.dumps(report,indent=2))
finally:b.stop()
