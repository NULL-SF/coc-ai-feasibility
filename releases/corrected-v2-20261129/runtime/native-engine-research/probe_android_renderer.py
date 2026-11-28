"""Create the original GLES context on an owned Android ImageReader window."""
import argparse
import json
import struct
from android_native_bridge import AndroidNativeRuntime
from engine_runtime import OUT

def main():
    parser=argparse.ArgumentParser();parser.add_argument('pid',type=int)
    parser.add_argument('window',type=lambda x:int(x,0),nargs='?')
    parser.add_argument('--existing',action='store_true');args=parser.parse_args()
    report={'original_game_pixels_rendered':False,'error':None,
            'surface':'Android AImageReader RGBA8888 1280x720; owned native window',
            'factory':'complete original 0x11ca5b0 with GLES3 flag, no null flag'}
    try:
        runtime=AndroidNativeRuntime(args.pid);report['module']=runtime.info
        if args.existing:
            context=runtime.read64(runtime.base+0x195f360)
        else:
            if not args.window:raise ValueError('A newly acquired owned native-window reference is required')
            parameters=runtime.alloc(0x80);output=runtime.alloc(16)
            runtime.mem_write(parameters,struct.pack('<II',24,8))
            runtime.mem_write(parameters+0x10,b'\x02')
            runtime.call(0x11ca5b0,output,parameters,args.window)
            context=runtime.read64(output)
        report['context']=hex(context)
        report['context_vtable']=hex(runtime.read64(context)-runtime.base)
        report['global_context_matches']=runtime.read64(runtime.base+0x195f360)==context
        report['egl_globals']={hex(offset):hex(runtime.read64(runtime.base+offset))
                               for offset in (0x196fbd8,0x196fbe0,0x196fbe8,0x196fbf0)}
        probe=runtime.session.create_script('''rpc.exports={query(){
          const m=Process.getModuleByName('libg.so'),egl=Process.getModuleByName('libEGL.so');
          const display=m.base.add(0x196fbd8).readPointer(),surface=m.base.add(0x196fbe8).readPointer(),context=m.base.add(0x196fbf0).readPointer();
          const queryContext=new NativeFunction(egl.getExportByName('eglQueryContext'),'int',['pointer','pointer','int','pointer']);
          const querySurface=new NativeFunction(egl.getExportByName('eglQuerySurface'),'int',['pointer','pointer','int','pointer']);
          let value=Memory.alloc(4),result={};
          result.context_query_success=!!queryContext(display,context,0x3098,value);result.gles_client_version=value.readS32();
          result.width_query_success=!!querySurface(display,surface,0x3057,value);result.width=value.readS32();
          result.height_query_success=!!querySurface(display,surface,0x3056,value);result.height=value.readS32();return result;
        }};''')
        probe.load();report['egl_validation']=probe.exports_sync.query()
        report['original_renderer_shader_version']=runtime.call(0x131d370,context,0)&0xffffffff
    except Exception as exc:report['error']=str(exc)
    (OUT/'android-renderer-probe.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
