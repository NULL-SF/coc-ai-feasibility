"""Drive whole original SC6, MovieClip, Stage and offscreen-pass functions."""
import argparse
import json
from android_native_bridge import AndroidNativeRuntime
from engine_runtime import OUT

DRAW=r'''
const game=Process.getModuleByName('libg.so');
const calloc=new NativeFunction(Process.getModuleByName('libc.so').getExportByName('calloc'),'pointer',['size_t','size_t']);
const events=[];
function call(offset,args){
 events.push('enter '+offset.toString(16));
 const fn=new NativeFunction(game.base.add(offset),'uint64',args.map(()=> 'uint64'),{exceptions:'steal'});
 const value=fn(...args.map(x=>uint64(x.toString())));
 events.push('return '+offset.toString(16));return value;
}
rpc.exports={draw(clipAddress,delta){
 let result={events,original_game_pixels_read_back:false};
 try{
  const clip=ptr(clipAddress),stage=game.base.add(0x195c078).readPointer();
  const target=calloc(1,0x60),pass=calloc(1,0x80),texture=calloc(1,16);
  call(0x109a220,[target,0,1,0,1,1,0,0]);
  call(0x109a270,[target,512,512]);
  call(0x109ab20,[pass,target,0,0,512,512]);
  call(0x11cc590,[pass]);
  call(0x10f6aa0,[stage,0,0,512,512]);
  const matrix=calloc(1,24),color=calloc(1,8);
  [4,0,0,4,256,256].forEach((v,i)=>matrix.add(i*4).writeFloat(v));color.writeU32(0xffffffff);
  const update=new NativeFunction(game.base.add(0x10d97f0),'uint8',['pointer','pointer','pointer','int','float'],{exceptions:'steal'});
  events.push('enter original MovieClip update');result.update_return=update(clip,matrix,color,0,delta);events.push('return original MovieClip update');
  call(0x10fc160,[stage,0]);
  call(0x11cc650,[pass]);
  call(0x109aed0,[target]);
  call(0x109af40,[texture,target]);
  result.target=target.toString();result.texture=texture.readPointer().toString();
  result.texture_shared=texture.toString();result.pass=pass.toString();
 }catch(e){result.error=e.toString();if(e.context)result.native_context=e.context;}
 return result;
}};
'''

def main():
    parser=argparse.ArgumentParser();parser.add_argument('pid',type=int)
    parser.add_argument('--export',default='barbarian1_idle1_1')
    parser.add_argument('--delta',type=float,default=0.0)
    args=parser.parse_args()
    runtime=AndroidNativeRuntime(args.pid)
    report={'pid':args.pid,'export':args.export,'delta':args.delta,'scene_pixels_exported':False}
    try:
        swf=runtime.alloc(0x240);runtime.call(0x1108310,swf)
        path=runtime.string('sc/chr_barbarian.sc')
        report['sc6_loaded']=bool(runtime.call(0x1105920,swf,path,0,path,0,path,1)&255)
        if not report['sc6_loaded']:raise RuntimeError('Original SC6 loader rejected input')
        runtime.call(0x10f6960,0)
        clip=runtime.call(0x1109640,swf,runtime.put(args.export.encode()+b'\0'),0)
        if not clip:raise RuntimeError('Original MovieClip factory returned null')
        report['swf']=hex(swf);report['clip']=hex(clip)
        script=runtime.session.create_script(DRAW);script.load()
        report['draw']=script.exports_sync.draw(hex(clip),args.delta)
    except Exception as exc:report['error']=str(exc)
    (OUT/'android-movieclip-draw-probe.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
