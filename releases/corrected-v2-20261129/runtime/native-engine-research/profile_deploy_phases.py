"""Time unmodified native tick, draw and readback phases in a fresh component."""
import json,time
from types import SimpleNamespace
from engine_runtime import ROOT,OUT
from serve_original_battle import Battle,COMMANDS,RESOURCES
from native_visual_stepper import create_stepper
from probe_first_battle import SCENARIO
b=Battle();rows=[];current={}
try:
 case=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0]
 b.create(dict(case,layout=SCENARIO));r=b.runtime
 b.stepper.unload()
 extra="""const timings=[];for(const entry of [0x7e3bd0,0x7e6d00,0x7e5e00,0x7e6990,0x8023b0,0xeb31e0,0x7df300,0x7e7820,0x11f0450,0x109cb60,0x109c560,0x1166520])Interceptor.attach(Process.getModuleByName('libg.so').base.add(entry),{onEnter(a){this.started=Date.now();this.info={};try{const str=p=>{const n=p.add(4).readS32();if(n<0||n>500)return '<invalid>';return (n>=8?p.add(8).readPointer():p.add(8)).readUtf8String(n);};if(entry===0x7e5e00){const data=a[0].add(0x80).readPointer();this.info={name:str(data.add(8)),file:str(data.add(0x118)),type:data.add(0x7c).readS32()};}if(entry===0x109cb60)this.info={file:str(a[0]),clip:str(a[1])};if(entry===0x109c560)this.info={file:a[0].readUtf8String()};}catch(e){this.info.error=e.toString();}},onLeave(){const ms=Date.now()-this.started;if(ms>20)timings.push({entry:'0x'+entry.toString(16),ms,info:this.info});}});rpc.exports.takeTimings=()=>{const v=timings.splice(0);return v;};"""
 b.stepper=create_stepper(r,COMMANDS.replace('__LEVEL__',hex(b.env.level)),RESOURCES,extra_source=extra)
 b.command_observer=b.resource_observer=b.stepper
 rpc=b.stepper.exports_sync
 class TimedRPC:
  def __getattr__(self,name):
   fn=getattr(rpc,name)
   def call(*args):
    started=time.perf_counter()
    try:return fn(*args)
    finally:current[name]=current.get(name,0)+time.perf_counter()-started
   return call
 b.stepper=SimpleNamespace(exports_sync=TimedRPC())
 def jpeg(delta=0,quality=80):
  r=b.renderer.draw.exports_sync;t=time.perf_counter();d=r.draw(hex(b.game),delta,False);current['draw']=time.perf_counter()-t
  if d.get('error'):raise RuntimeError(d)
  t=time.perf_counter();rb=r.readback(d['texture_shared'],quality);current['readback_jpeg']=time.perf_counter()-t
  if rb.get('error'):raise RuntimeError(rb)
  t=time.perf_counter();data=r.pixels();current['transport']=time.perf_counter()-t;return data
 b.renderer.jpeg=jpeg
 for step in range(0,80,2):
  current={'step':step};actions=[{'kind':'troop','data':4000000,'x':16,'y':24,'offset':0}] if step%4==0 else []
  t=time.perf_counter();b.advance({'steps':2,'actions':actions});current['total']=time.perf_counter()-t;rows.append(current)
  if current['total']>.15:current['native_timings']=rpc.take_timings();print(current,flush=True)
 (ROOT/'android-runtime/deploy-phase-profile.json').write_text(json.dumps(rows,indent=2))
finally:b.stop()
