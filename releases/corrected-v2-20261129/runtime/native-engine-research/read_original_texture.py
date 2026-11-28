"""Read a texture through the original engine's blit encoder and staging buffer."""
import argparse
import hashlib
import json
from android_native_bridge import AndroidNativeRuntime
from engine_runtime import OUT

SCRIPT=r'''
const m=Process.getModuleByName('libg.so');
const alloc=new NativeFunction(Process.getModuleByName('libc.so').getExportByName('calloc'),'pointer',['size_t','size_t']);
let events=[],pixels=null;
function call(offset,args){events.push('enter '+offset.toString(16));const fn=new NativeFunction(m.base.add(offset),'uint64',args.map(()=> 'uint64'),{exceptions:'steal'});let value=fn(...args.map(x=>uint64(x.toString())));events.push('return '+offset.toString(16));return value;}
rpc.exports={readback(textureShared){let result={events};try{
 const context=m.base.add(0x195f360).readPointer();
 const descriptor=alloc(1,32),buffer=alloc(1,16),command=alloc(1,16),encoder=alloc(1,16);
 descriptor.writeU32(512*512*4);descriptor.add(4).writeU32(8);
 call(0x131cf20,[buffer,context,descriptor]);call(0x131ca60,[context]);
 result.buffer=buffer.readPointer().toString();
 const actual=buffer.readPointer();
 result.buffer_size=actual.add(0x40).readU32();result.storage=actual.add(0x44).readU32();
 result.cpu_storage=actual.add(0x58).readPointer().toString();
 if(result.buffer_size!==512*512*4||result.storage!==8||actual.add(0x58).readPointer().isNull())throw Error('Original staging-buffer fields do not match requested storage');
 call(0x131d0f0,[command,context]);call(0x131f960,[encoder,command.readPointer()]);
 call(0x1320490,[encoder.readPointer(),ptr(textureShared),0,buffer,0,512*4,0,0,512,512,1]);
 call(0x11d1360,[encoder.readPointer()]);call(0x131fd10,[command.readPointer()]);
 call(0x131ff20,[command.readPointer()]);
 const map=new NativeFunction(m.base.add(0x132ce00),'pointer',['pointer','uint64','uint64','int'],{exceptions:'steal'});
 const address=map(buffer.readPointer(),0,512*512*4,0);result.mapped=address.toString();
 pixels=address.readByteArray(512*512*4);call(0x132d1b0,[buffer.readPointer()]);
 }catch(e){result.error=e.toString();if(e.context)result.native_context=e.context;}return result;},pixels(){return pixels;}};
'''

def main():
    p=argparse.ArgumentParser();p.add_argument('pid',type=int);args=p.parse_args()
    source=json.loads((OUT/'android-movieclip-draw-probe.json').read_text())
    if source['pid']!=args.pid:raise RuntimeError('Draw and readback process IDs differ')
    runtime=AndroidNativeRuntime(args.pid);script=runtime.session.create_script(SCRIPT);script.load()
    result=script.exports_sync.readback(source['draw']['texture_shared'])
    result.update(pid=args.pid,export=source['export'],delta=source.get('delta',0),
                  row_order='raw: OpenGL bottom-up; PNG: top-down',
                  full_client_pixel_equivalence_verified=False)
    if not result.get('error'):
        raw=script.exports_sync.pixels();(OUT/'render-assets/original-barbarian-readback.rgba').write_bytes(raw)
        result['rgba_sha256']=hashlib.sha256(raw).hexdigest()
        result['unique_rgba_colors']=len({raw[i:i+4] for i in range(0,len(raw),4)})
        result['nonzero_alpha_pixels']=sum(raw[i]!=0 for i in range(3,len(raw),4))
        from PIL import Image
        Image.frombytes('RGBA',(512,512),raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(OUT/'render-assets/original-barbarian-readback.png')
        result['original_game_pixels_read_back']=result['nonzero_alpha_pixels']>0
    (OUT/'android-texture-readback.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
