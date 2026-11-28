"""Bounded original GPU-copy pipeline; every mapped copy is completed first.

Contains no drawing or simulation code. The original copy command and its
completion wait are unchanged; three retained staging buffers overlap the GPU,
CPU observations and transport encoding instead of serially waiting each time.
"""

SOURCE = r'''
const m=Process.getModuleByName('libg.so');
const alloc=new NativeFunction(Process.getModuleByName('libc.so').getExportByName('calloc'),'pointer',['size_t','size_t']);
const free=new NativeFunction(Process.getModuleByName('libc.so').getExportByName('free'),'void',['pointer']);
const releaseShared=new NativeFunction(Process.getModuleByName('libc++_shared.so').getExportByName('_ZNSt6__ndk119__shared_weak_count16__release_sharedEv'),'void',['pointer']);
const codec=Module.load('/data/local/tmp/coc-native/libcoc_jpeg_transport_v4.so');
const ready=new NativeFunction(codec.getExportByName('original_copy_ready'),'int',['uint64','uint64']);
const submit=new NativeFunction(codec.getExportByName('submit_rgba_jpeg'),'uint64',['pointer','int','int','int','uint64','uint64']);
const copy=new NativeFunction(codec.getExportByName('copy_latest_jpeg'),'int',['pointer','int','uint64','int']);
const map=new NativeFunction(m.base.add(0x132ce00),'pointer',['pointer','uint64','uint64','int'],{exceptions:'steal'});
const jpegCopy=Memory.alloc(4*1024*1024),queue=[],slots=[],functions=new Map();
let context=null,pixels=null,lastSubmitted=uint64(0),captures=0,skipped=0;
function call(off,args){let fn=functions.get(off+':'+args.length);if(!fn){fn=new NativeFunction(m.base.add(off),'uint64',args.map(()=>'uint64'),{exceptions:'steal'});functions.set(off+':'+args.length,fn);}return fn(...args.map(x=>uint64(x.toString())));}
function release(slot){const owner=slot.add(8).readPointer();if(!owner.isNull())releaseShared(owner);free(slot);}
function isReady(slot){return !!ready(uint64(m.base.toString()),uint64(slot.command.readPointer().toString()));}
function consume(slot,quality){
 // This remains the original completion wait, even when the ready check says
 // it can complete immediately. The buffer is never read while GPU-owned.
 call(0x131ff20,[slot.command.readPointer()]);
 const address=map(slot.buffer.readPointer(),0,1280*720*4,0);
 if(address.isNull())throw Error('Original GPU map returned null');
 if(quality){lastSubmitted=submit(address,1280,720,quality,uint64(slot.step),uint64(slot.cameraRevision));if(lastSubmitted.equals(0))throw Error('JPEG submission failed');}
 else pixels=address.readByteArray(1280*720*4);
 call(0x132d1b0,[slot.buffer.readPointer()]);
 release(slot.encoder);release(slot.command);slot.command=null;slot.encoder=null;
}
function drain(force,quality,until){
 while(queue.length){const slot=queue[0];if(!force&&!isReady(slot))break;queue.shift();consume(slot,quality);if(slot===until)break;}
}
function initialize(){
 const current=m.base.add(0x195f360).readPointer();
 if(context!==null){if(!context.equals(current))throw Error('Original GPU context changed');return;}
 context=current;
 for(let i=0;i<3;i++){
  const descriptor=alloc(1,32),buffer=alloc(1,16);descriptor.writeU32(1280*720*4);descriptor.add(4).writeU32(8);
  call(0x131cf20,[buffer,context,descriptor]);slots.push({descriptor,buffer,command:null,encoder:null,step:0});
 }
 // Initialize all retained buffers once. Draw/copy submissions subsequently
 // share the original FIFO context queue, each copy has its own completion.
 call(0x131ca60,[context]);
 for(const slot of slots){const p=slot.buffer.readPointer();if(p.isNull()||p.add(0x40).readU32()!==1280*720*4||p.add(0x44).readU32()!==8||p.add(0x58).readPointer().isNull())throw Error('Original staging-buffer layout mismatch');}
}
rpc.exports={canCapture(wait){if(wait||!slots.length||slots.some(s=>s.command===null)||queue.some(isReady))return true;skipped++;return false;},
 readback(textureShared,quality,step,wait,cameraRevision){
  const result={};try{
   initialize();const force=!!wait||!quality;
   drain(false,quality);
   let slot=slots.find(s=>s.command===null);
   if(!slot&&force){const oldest=queue.shift();consume(oldest,quality);slot=oldest;}
   if(!slot)throw Error('GPU queue full without capture guard');
   slot.command=alloc(1,16);slot.encoder=alloc(1,16);slot.step=step||0;slot.cameraRevision=cameraRevision||0;
   call(0x131d0f0,[slot.command,context]);call(0x131f960,[slot.encoder,slot.command.readPointer()]);
   call(0x1320490,[slot.encoder.readPointer(),ptr(textureShared),0,slot.buffer,0,1280*4,0,0,1280,720,1]);
   call(0x11d1360,[slot.encoder.readPointer()]);call(0x131fd10,[slot.command.readPointer()]);queue.push(slot);captures++;
   drain(force,quality,force?slot:null);
   if(quality){const size=copy(jpegCopy,4*1024*1024,force?lastSubmitted:uint64(0),1000);if(size<=0)throw Error('JPEG output failed '+size);pixels=jpegCopy.readByteArray(size);}
  }catch(e){result.error=e.toString();if(e.context)result.native_context=e.context;}return result;
 },pixels(){return pixels;},pipelineStats(){return {captures,skipped,pending_gpu_copies:queue.length,capacity:slots.length};}
};
'''
