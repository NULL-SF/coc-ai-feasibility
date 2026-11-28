"""Warm and retain original packed particle assets before advancing battle time."""
import json,time,struct,gzip
from engine_runtime import ROOT,OUT
from serve_original_battle import Battle
from probe_first_battle import SCENARIO
b=Battle();report={'assets':[],'timings':[]}
try:
 case=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0];b.create(dict(case,layout=SCENARIO));r=b.runtime
 manager=r.call(0x1134260);table=r.call(0xe8a490,r.read64(manager+8),9)
 script=r.session.create_script("""rpc.exports={find(address){const table=ptr(address),array=table.add(8).readPointer(),count=table.add(0x14).readU32();if(count>20000)throw Error('Invalid table size');for(let i=0;i<count;i++){const d=array.add(i*8).readPointer(),s=d.add(8),n=s.add(4).readS32();if(n<0||n>300)throw Error('Invalid name length');const name=(n>=8?s.add(8).readPointer():s.add(8)).readUtf8String(n);if(name==='Deploy')return {pointer:d.toString(),id:d.add(0x18).readS32()};}throw Error('Native Deploy emitter not found');}};""")
 script.load();found=script.exports_sync.find(hex(table));script.unload();data=int(found['pointer'],16)
 count=struct.unpack('<i',r.mem_read(data+0x7c,4))[0];assert 0<count<100
 begin=r.read64(data+0x70);report['emitter']=found;report['count']=count
 for i in range(count):
  slot=r.alloc(16);t=time.perf_counter();r.call(0x7781b0,slot,begin+16*i);elapsed=time.perf_counter()-t
  assert r.read64(slot),'Original particle asset resolution failed'
  report['assets'].append({'slot':hex(slot),'load_seconds':elapsed})
  print('PREWARM',report['assets'][-1],flush=True)
 for step in range(0,80,2):
  actions=[{'kind':'troop','data':4000000,'x':16,'y':24,'offset':0}] if step%4==0 else []
  t=time.perf_counter();b.advance({'steps':2,'actions':actions});elapsed=time.perf_counter()-t
  report['timings'].append({'step':step,'seconds':elapsed})
  if elapsed>.15:print('SLOW',step,elapsed,flush=True)
 while not b.frames[-1]['ended']:b.advance({'steps':120})
 reference=json.load(gzip.open(OUT/'android-baseline-comparison.json.gz'))['frames'];report['frames_equal']=b.frames==reference;report['frames']=len(b.frames)
 assert report['frames_equal'],'Prewarming changed original logical state'
 (ROOT/'android-runtime/particle-asset-cache-probe.json').write_text(json.dumps(report,indent=2));print({'all_frames_equal':report['frames_equal'],'max_step_seconds':max(i['seconds'] for i in report['timings'])},flush=True)
finally:b.stop()
