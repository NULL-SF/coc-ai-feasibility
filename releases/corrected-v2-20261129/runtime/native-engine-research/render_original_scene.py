"""Render the original Stage tree and read its real GPU output.

No battle objects, geometry, transforms, sprites, or effects are drawn by Python
or JavaScript. The host only creates an output target and invokes native passes.
"""
import hashlib
import json
import struct
from PIL import Image
from engine_runtime import OUT
from read_original_texture import SCRIPT as READBACK
from pipelined_original_readback import SOURCE as PIPELINED_READBACK

NATIVE_CALL_CACHE = r'''
const nativeWrappers=new Map();
function cachedNative(address,result,args,options){
 const key=address.toString()+':'+result+':'+args.join(',');
 let fn=nativeWrappers.get(key);
 if(!fn){fn=new NativeFunction(address,result,args,options);nativeWrappers.set(key,fn);}
 return fn;
}
'''

GPU_BACKEND_PROBE = r'''
let capturedGpuBackend=null;
const gpuProbeHooks=[];
try{
 const egl=Process.getModuleByName('libEGL.so'),gles=Process.getModuleByName('libGLESv2.so');
 const getString=new NativeFunction(gles.getExportByName('glGetString'),'pointer',['uint']);
 const getContext=new NativeFunction(egl.getExportByName('eglGetCurrentContext'),'pointer',[]);
 for(const entry of ['glDrawElements','glDrawArrays'])gpuProbeHooks.push(Interceptor.attach(gles.getExportByName(entry),{onEnter(){
  if(capturedGpuBackend!==null)return;
  const context=getContext();if(context.isNull())return;
  const text=k=>{const p=getString(k);return p.isNull()?null:p.readUtf8String()};
  const renderer=text(0x1f01),vendor=text(0x1f00);
  if(!renderer)return;
  const software=/swiftshader|llvmpipe|softpipe|software rasterizer/i.test(renderer);
  capturedGpuBackend={context:context.toString(),thread_id:Process.getCurrentThreadId(),vendor,renderer,version:text(0x1f02),hardware_accelerated:!software&&/nvidia|amd|ati|intel|adreno|mali|powervr|apple/i.test(renderer+' '+vendor),evidence:'glGetString on actual original GL draw thread'};
  setImmediate(()=>{for(const h of gpuProbeHooks)h.detach();});
 }}));
}catch(e){capturedGpuBackend={error:String(e),hardware_accelerated:null};}
'''

DRAW = NATIVE_CALL_CACHE + GPU_BACKEND_PROBE + r'''
const m=Process.getModuleByName('libg.so');
const alloc=cachedNative(Process.getModuleByName('libc.so').getExportByName('calloc'),'pointer',['size_t','size_t']);
const releaseShared=cachedNative(Process.getModuleByName('libc++_shared.so').getExportByName('_ZNSt6__ndk119__shared_weak_count16__release_sharedEv'),'void',['pointer']);
function release(slot){const owner=slot.add(8).readPointer();if(!owner.isNull())releaseShared(owner);slot.writePointer(ptr(0));slot.add(8).writePointer(ptr(0));}
let target=null,pass=alloc(1,0x80),texture=alloc(1,16);
let projectionProbe=null;
let events=[];
function call(o,a){events.push('enter '+o.toString(16));let v=cachedNative(m.base.add(o),'uint64',a.map(()=>'uint64'),{exceptions:'steal'})(...a.map(x=>uint64(x.toString())));events.push('return '+o.toString(16));return v;}
// Original GPU frame resource lifecycle. The window-system wrapper
// 0x131c990 also accesses a swapchain, which this offscreen target does not own.
// Invoke its complete shared-core implementation and matching end function.
rpc.exports={gpuInfo(){return capturedGpuBackend;},beginFrame(){call(0x11cb340,[m.base.add(0x195f360).readPointer()]);},
endFrame(){
 // Original Application frame-end 0x6439d2 finalizes font atlas work. A
 // closed popup can otherwise leave newly updated result digits absent.
 try{call(0x10ed1f0,[]);}finally{call(0x11cb360,[m.base.add(0x195f360).readPointer()]);}
},camera(game,value){
 const camera=ptr(game).add(0x1a8).readPointer();
 if(value){cachedNative(m.base.add(0x1091ec0),'void',['pointer','float','float','float'],{exceptions:'steal'})(camera,value.x,value.y,value.zoom);
 // Apply the original camera controller's constraints. The raw pose setter
 // alone can place the camera below the native minimum and expose scenery
 // mesh boundaries. Zero delta is invalid in this controller (division by dt).
 cachedNative(m.base.add(0x8f0cd0),'uint8',['pointer','float','float'],{exceptions:'steal'})(camera,0.016,0.016);
 call(0xbf9be0,[ptr(game)]);}
 return {x:camera.add(0x140).readFloat(),y:camera.add(0x144).readFloat(),zoom:camera.add(0x148).readFloat(),source:'original camera setter 0x1091ec0'};
},objectCounts(){let manager=m.base.add(0x194f2d0).readPointer();let result=[];for(let k=0;k<11;k++)result.push(manager.add(0x20+k*24).readPointer().sub(manager.add(0x18+k*24).readPointer()).toInt32()/8);return result;},toWorld(game,sx,sy){
 if(projectionProbe===null){projectionProbe=alloc(1,0x150);call(0x8f3f50,[projectionProbe,0]);}
 const village=ptr(call(0x8f3650,[ptr(game).add(0x20),0]).toString());
 const project=cachedNative(m.base.add(0x8f42e0),'void',['pointer','float','float','float','int'],{exceptions:'steal'});
 function point(x,y){project(projectionProbe,x,y,0,0);let px=projectionProbe.add(0x20).readFloat(),py=projectionProbe.add(0x24).readFloat();let p=village;
  for(let i=0;!p.isNull()&&i<64;i++){let a=p.add(0x10).readFloat(),b=p.add(0x14).readFloat(),c=p.add(0x18).readFloat(),d=p.add(0x1c).readFloat();let nx=a*px+c*py+p.add(0x20).readFloat();py=b*px+d*py+p.add(0x24).readFloat();px=nx;p=p.add(0x38).readPointer();}
  return [px,py];}
 const p=point(0,0),qx=point(1,0),qy=point(0,1),a=qx[0]-p[0],b=qx[1]-p[1],c=qy[0]-p[0],d=qy[1]-p[1],det=a*d-b*c;
 if(Math.abs(det)<1e-12)throw Error('Original scene projection is singular');let dx=sx-p[0],dy=sy-p[1];
 return {x:(d*dx-c*dy)/det,y:(a*dy-b*dx)/det,source:'original 0x8f42e0 projection and live original scene transforms'};
},updateViews(simulationDelta,realDelta,frameControls=false){
 const manager=m.base.add(0x194f2d0).readPointer();
 const effects=m.base.add(0x19505e8).readPointer();
 if(manager.isNull()||effects.isNull())throw Error('Original visual managers are missing');
 for(const [entry,owner] of [[0x8212a0,manager],[0x837ef0,effects],[0x8211e0,manager]])cachedNative(m.base.add(entry),'void',['pointer','float','float'],{exceptions:'steal'})(owner,simulationDelta,realDelta);
 if(frameControls && typeof combatHudAPI!=='undefined' && originalControlsEnabled)combatHudAPI.updateCombatHud(realDelta);
 const game=m.base.add(0x19514b0).readPointer();
 if(game.add(0x1e8).readU8()===0){const particles=m.base.add(0x194edd0).readPointer();if(particles.isNull())throw Error('Original particle manager missing');cachedNative(m.base.add(0x7e3bd0),'void',['pointer','float','float'],{exceptions:'steal'})(particles,simulationDelta,realDelta);}
 const camera=game.add(0x1a8).readPointer();
 cachedNative(m.base.add(0x8f0cd0),'uint8',['pointer','float','float'],{exceptions:'steal'})(camera,simulationDelta,realDelta);
 // Original application frame end 0x6439c4 completes 3D animation work.
 // A transport batch may contain many original ticks without a GPU draw;
 // finish each tick's jobs so the next tick does not keep a stale pending
 // pose until the browser requests an image.
 cachedNative(m.base.add(0x66cb20),'void',[],{exceptions:'steal'})();
},draw(game,delta,worldOnly){events=[];let result={events,world_only:worldOnly};try{
 const stage=m.base.add(0x195c078).readPointer();
 release(texture);
 call(0xbf9be0,[ptr(game)]);
 // Original application frame 0x643477 invalidates the 3D atlas before
 // Stage traversal; the native 3D node waits for its own animation jobs.
 call(0x66caf0,[]);
 if(target===null){target=alloc(1,0x60);call(0x109a220,[target,0,1,0,1,1,0,0]);call(0x109a270,[target,1280,720]);}
 call(0x109ab20,[pass,target,0,0,1280,720]);
 call(0x11cc590,[pass]);
 call(0x10f6aa0,[stage,0,0,1280,720]);
 events.push('enter original Stage traversal');
 if(worldOnly){
  const app=ptr(call(0x63ef00,[]).toString()),layer=app.add(0x120).readPointer();
  const matrix=alloc(1,24),color=alloc(1,8);
  [1,0,0,1,0,0].forEach((v,i)=>matrix.add(i*4).writeFloat(v));color.writeU32(0xffffffff);
  cachedNative(m.base.add(0x10f2fe0),'uint8',['pointer','pointer','pointer','int','float'],{exceptions:'steal'})(layer,matrix,color,0,delta);
 }else cachedNative(m.base.add(0x10f7040),'void',['pointer','float'],{exceptions:'steal'})(stage,delta);
 events.push('return original Stage traversal');
 call(0x10fc160,[stage,0]);
 call(0x11cc650,[pass]);call(0x109aed0,[target]);call(0x109af40,[texture,target]);release(pass);
 result.texture_shared=texture.toString();
 }catch(e){result.error=e.toString();if(e.context)result.native_context=e.context;}
 return result;
}};
'''


class SceneRenderer:
    def __init__(self, runtime, game, codec='async_native', pipeline=True):
        self.runtime, self.game = runtime, game
        self.codec = codec
        self.last_sequence = 0
        self.last_image_step = 0
        self.last_camera_revision = 0
        width, height = 1280, 720
        self.width, self.height = width, height
        draw_source = DRAW.replace('target,1280,720', f'target,{width},{height}').replace('pass,target,0,0,1280,720', f'pass,target,0,0,{width},{height}')

        # Only change the output dimensions of the proven native readback path.
        reader = READBACK.replace('512*512*4', f'{width}*{height}*4').replace('512*4', f'{width}*4').replace(',512,512,1', f',{width},{height},1')
        reader = reader.replace('let events=[],pixels=null;', '''let events=[],pixels=null;
const releaseShared=new NativeFunction(Process.getModuleByName('libc++_shared.so').getExportByName('_ZNSt6__ndk119__shared_weak_count16__release_sharedEv'),'void',['pointer']);
const free=new NativeFunction(Process.getModuleByName('libc.so').getExportByName('free'),'void',['pointer']);
function release(slot){let owner=slot.add(8).readPointer();if(!owner.isNull())releaseShared(owner);free(slot);}
''')
        reader = reader.replace('let result={events};try{', 'events=[];let result={events};try{')
        reader = reader.replace("call(0x132d1b0,[buffer.readPointer()]);", "call(0x132d1b0,[buffer.readPointer()]);release(encoder);release(command);release(buffer);free(descriptor);")
        reader = reader.replace('readback(textureShared){', 'readback(textureShared,quality){')
        reader = reader.replace(f'pixels=address.readByteArray({width}*{height}*4);', """if(quality){
 const host=Process.getModuleByName('liboffline_art_host.so');
 const encode=new NativeFunction(host.getExportByName('encode_component_rgba'),'int',['pointer','int','int','int']);
 const data=new NativeFunction(host.getExportByName('component_jpeg_data'),'pointer',[]);
 const size=encode(address,1280,720,quality);if(size<=0)throw Error('JPEG transport encoder failed: '+size);
 pixels=data().readByteArray(size);
 }else pixels=address.readByteArray(1280*720*4);""".replace('1280*720', f'{width}*{height}').replace('address,1280,720,quality', f'address,{width},{height},quality'))
        if codec in ('native', 'async_native'):
            reader = reader.replace("Process.getModuleByName('liboffline_art_host.so')", "Module.load('/data/local/tmp/coc-native/libcoc_jpeg_transport_v4.so')")
            reader = reader.replace("'encode_component_rgba'", "'encode_rgba_jpeg'").replace("'component_jpeg_data'", "'rgba_jpeg_data'")
        if codec == 'async_native':
            reader = reader.replace('readback(textureShared,quality){', 'readback(textureShared,quality,step,wait,cameraRevision){')
            reader = reader.replace('let events=[],pixels=null;', 'let events=[],pixels=null;const jpegCopy=Memory.alloc(4*1024*1024);')
            start = reader.index(" const encode=new NativeFunction(host.getExportByName('encode_rgba_jpeg')")
            end = reader.index('\n }else pixels=', start)
            reader = reader[:start]+"""
 const submit=new NativeFunction(host.getExportByName('submit_rgba_jpeg'),'uint64',['pointer','int','int','int','uint64','uint64']);
 const copy=new NativeFunction(host.getExportByName('copy_latest_jpeg'),'int',['pointer','int','uint64','int']);
 const submitted=submit(address,1280,720,quality,uint64(step||0),uint64(cameraRevision||0));
 if(submitted.equals(0))throw Error('JPEG worker submission failed');
 const size=copy(jpegCopy,4*1024*1024,wait?submitted:uint64(0),1000);
 if(size<=0)throw Error('JPEG worker output failed: '+size);
 pixels=jpegCopy.readByteArray(size);"""+reader[end:]
        if pipeline:
            if codec != 'async_native':
                raise ValueError('GPU pipeline requires the asynchronous transport codec')
            reader = PIPELINED_READBACK
        # Preserve the exact draw/readback order, avoiding two extra RPC trips.
        source = 'const drawAPI=(()=>{' + draw_source.replace('rpc.exports={', 'return {') + '})();\n'
        source += 'const readAPI=(()=>{' + reader.replace('rpc.exports={', 'return {') + '})();\n'
        source += """rpc.exports={...drawAPI,...readAPI,image(game,delta,quality,step,wait,cameraRevision){
 drawAPI.beginFrame();try{const draw=drawAPI.draw(game,delta,false);if(draw.error)throw Error(JSON.stringify(draw));
 const read=readAPI.readback(draw.texture_shared,quality,step,wait,cameraRevision);if(read.error)throw Error(JSON.stringify(read));
 return readAPI.pixels();}finally{drawAPI.endFrame();}
}};"""
        if pipeline:
            source = source.replace('rpc.exports={...drawAPI,...readAPI,image', 'let deferredDelta=0;rpc.exports={...drawAPI,...readAPI,image')
            source = source.replace(' drawAPI.beginFrame();try{const draw=drawAPI.draw(game,delta,false);', ' deferredDelta+=delta;if(!readAPI.canCapture(wait))return readAPI.pixels();drawAPI.beginFrame();try{const draw=drawAPI.draw(game,deferredDelta,false);deferredDelta=0;')
        self.draw = self.reader = runtime.session.create_script(source)
        self.draw.load()

    def pixels(self, delta=0.0):
        self.draw.exports_sync.begin_frame()
        try:
            draw = self.draw.exports_sync.draw(hex(self.game), delta, False)
            if draw.get('error'):
                raise RuntimeError(draw)
            readback = self.reader.exports_sync.readback(draw['texture_shared'])
            if readback.get('error'):
                raise RuntimeError(readback)
            return self.reader.exports_sync.pixels()

        finally:
            self.draw.exports_sync.end_frame()

    def jpeg(self, delta=0.0, quality=92, step=0, wait=True, camera_revision=0):
        data = self.draw.exports_sync.image(hex(self.game), delta, quality, step, wait, camera_revision)
        if self.codec == 'async_native':
            self.last_sequence, self.last_image_step, self.last_camera_revision = struct.unpack_from('<QQQ', data)
            return data[24:]
        return data

    def capture(self, name='original-scene', delta=0.0, world_only=False):
        report = {'pid': self.runtime.info['process'], 'game': hex(self.game),
                  'official_client_pixel_equivalence_verified': False}
        self.draw.exports_sync.begin_frame()
        try:
            report['draw'] = self.draw.exports_sync.draw(hex(self.game), delta, world_only)
            if not report['draw'].get('error'):
                report['readback'] = self.reader.exports_sync.readback(report['draw']['texture_shared'])
                if not report['readback'].get('error'):
                    raw = self.reader.exports_sync.pixels()
                    output = OUT / 'render-assets' / (name + '.png')
                    Image.frombytes('RGBA', (1280, 720), raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(output)
                    report.update(file=str(output), rgba_sha256=hashlib.sha256(raw).hexdigest(),
                                  alpha_pixels=sum(raw[i] != 0 for i in range(3, len(raw), 4)),
                                  unique_colors=len(set(zip(raw[::4], raw[1::4], raw[2::4], raw[3::4]))))
        finally:
            self.draw.exports_sync.end_frame()
        (OUT / (name + '.json')).write_text(json.dumps(report, indent=2))
        return report
