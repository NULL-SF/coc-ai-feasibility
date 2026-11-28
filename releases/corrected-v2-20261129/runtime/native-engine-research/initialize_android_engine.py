"""Initialize original battle data using real Bionic and whole native functions."""
import argparse
import json
import os
import struct
import time
import zipfile
from pathlib import Path
from android_native_bridge import AndroidNativeRuntime
from engine_runtime import ROOT, OUT
from probe_packed_assets import register_types


def main():
    parser=argparse.ArgumentParser();parser.add_argument('pid',type=int)
    parser.add_argument('--output',type=Path,default=OUT/'android-engine-initialization.json')
    parser.add_argument('--frida-address');args=parser.parse_args()
    runtime=AndroidNativeRuntime(args.pid,address=args.frida_address)
    report={'pid':args.pid,'module':runtime.info,'stage':'attached','error':None,
            'execution':'Android/Bionic; original APK shared libraries; no modeled libc/C++ imports; no instruction fragments'}
    try:
        # The original RNG constructor adds one to its input seed once the
        # library has been loaded for >=16 seconds (0x113c710). Match this
        # documented startup condition by waiting, never replacing its clock
        # or editing its seed/global state.
        startup=runtime.read64(runtime.base+0x195ce60)
        cached=runtime.read64(runtime.base+0x195ce68)
        if cached and cached-startup<16:
            raise RuntimeError('Original RNG cached the early-start branch; start a fresh component process')
        delay=max(0,17-(runtime.info['unix_seconds']-startup))
        if delay:
            print('Waiting for original RNG startup condition',delay,'seconds',flush=True)
            time.sleep(delay)
        report['rng_startup_condition']={'library_start_unix':startup,'cached_time_before_initialization':cached,
                                         'wait_seconds':delay,'required_elapsed_seconds':16,'clock_or_seed_patched':False}
        # Reproduce the application's filesystem initialization using its whole
        # native functions. The backend reads actual extracted APK files.
        runtime.call(0x11f7020)
        filesystem=runtime.call(0x11f70e0)
        root=os.environ.get('COC_COMPONENT_ASSET_ROOT', '/data/local/tmp/coc-native/assets/').rstrip('/').encode()+b'/'
        root_string=runtime.alloc(24)
        runtime.mem_write(root_string,struct.pack('<QQQ',65,len(root),runtime.put(root+b'\0')))
        runtime.call(0x11f8950,filesystem,root_string)
        # Android's normal data-backend factory chooses AAssetManager. This
        # standalone component has no JVM AssetManager; select the engine's own
        # POSIX backend constructor on the same backend storage instead.
        # This is component configuration, not evidence of full-client fidelity.
        runtime.call(0x11fd290,runtime.read64(filesystem+0x160),runtime.put(root+b'\0'),runtime.put(b'data:\0'))
        report['filesystem']='original manager; explicit original POSIX backend constructor; extracted APK assets (component configuration differs from app AAssetManager)'
        manager=runtime.alloc(16);runtime.call(0xedbca0,manager);runtime.call(0x11341c0,manager)
        order=runtime.call(0xeba100);count=struct.unpack('<I',runtime.mem_read(order+12,4))[0]
        report['csv_tables']=[]
        for index in range(count):
            node=runtime.read64(runtime.read64(order)+index*8)
            name=runtime.string_value(node+8).decode();kind=struct.unpack('<I',runtime.mem_read(node+24,4))[0]
            if runtime.call(0xe86700,kind):continue
            raw=(OUT/'decoded-assets'/name).read_bytes()
            csv=runtime.alloc(0x68)
            runtime.call(0x1131ba0,csv,runtime.put(raw),len(raw),runtime.string(name))
            runtime.call(0xebbc00,order,index,csv)
            report['csv_tables'].append(name)
        report['stage']='csv_loaded'
        print('CSV tables',len(report['csv_tables']),flush=True)
        owner=runtime.read64(runtime.base+0x194b340)
        if not owner:
            owner=runtime.alloc(0x70);runtime.call(0x776b20,owner)
        system=runtime.read64(owner+0x10);shared=owner+0x10
        report['owner_constructor']='original complete 0x776b20'
        report['registrations']=register_types(runtime)
        # The complete owner holds an access guard. Use the original upgrade
        # guard API and original empty callback type used in 0x776c65, rather
        # than pretending that the live access guard does not exist.
        callback=runtime.alloc(0x30)
        runtime.call(0x778ac0,0,callback)
        runtime.write64(callback+0x20,callback)
        modify_guard=runtime.alloc(0x48)
        runtime.call(0x1171f70,modify_guard,runtime.read64(owner+0x20),1,callback)
        report['packed_indexes']=[]
        with zipfile.ZipFile(ROOT/'apk-samples/international-18.647.5.apk') as apk:
            for name in ['data/assetdata.scindex','csv/assets_logic.scindex','csv/particle_emitters_logic.scindex',
                         'logic/capital_decos_logic.scindex','logic/decos_logic.scindex','logic/effects_logic.scindex']:
                runtime.call(0x1171b20,system,runtime.put(name.encode()+b'\0'))
                entry=runtime.read64(runtime.read64(system+0x18)-8)
                raw=apk.read('assets/'+name);blob=runtime.alloc(0x30)
                runtime.write64(blob+0x18,runtime.put(raw));runtime.write64(blob+0x28,len(raw))
                runtime.call(0x1171010,system,entry,blob)
                native_index=runtime.read64(entry+0x30)
                report['packed_indexes'].append({'path':name,'index':hex(native_index),
                    'first_vector_elements':(runtime.read64(native_index+0x60)-runtime.read64(native_index+0x58))//8})
        context=runtime.alloc(0x40);runtime.mem_write(context+0x20,struct.pack('<f',1.0))
        runtime.call(0x1171170,system,context)
        runtime.call(0x1171fe0,modify_guard)
        adapter='installed by original owner constructor'
        for entry in (0xe89d90,0xe89dc0,0xe89db0,0xe89da0):runtime.call(entry)
        report['stage']='packed_integrated';print('Packed assets integrated',flush=True)
        renderer=runtime.alloc(16);parameters=runtime.alloc(0x80)
        runtime.mem_write(parameters+0x10,b'\x20')
        runtime.call(0x11ca5b0,renderer,parameters,0)
        report['renderer']='original complete context factory with explicit null-backend flag'
        if not runtime.read64(runtime.base+0x195f360):raise RuntimeError('Original context factory did not install a context')
        runtime.call(0xe87770,32,0)
        report['reference_passes']=[]
        for function in (0xe87770,0xe87790):
            for kind in range(119):
                if kind==32:continue
                runtime.call(function,kind,0)
                report['reference_passes'].append([hex(function),kind])
        runtime.call(0xe877b0,0)
        report['stage']='ready';report['references_finalized']=True
        report['state']={'manager':manager,'owner':owner,'system':system,'shared':shared,'adapter':adapter,'renderer':renderer,'pid':args.pid}
        print('Original Android engine ready',flush=True)
    except Exception as exc:
        report['error']=str(exc)
        print('Initialization error:',str(exc),flush=True)
    args.output.write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
