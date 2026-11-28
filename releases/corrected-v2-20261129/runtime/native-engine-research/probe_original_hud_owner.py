import json,time
from engine_runtime import ROOT

def probe_hud_owner(b):
    r=b.runtime
    result={'pid':b.pid,'scope':'Isolated component probe; original native SDK owner/config only; UI callback registration not invoked',
            'sdk_owner_constructor':'0xc5a6f0','source':'0x64020a allocation size 0x2f8',
            'delegate_setup':'0x1398720, from original c5a940 at c5ac4a',
            'official_client_reference':False}
    before=b.observe()
    from original_jni_trace import attach
    tracer=attach(r)
    try:
        print('REGISTER_ORIGINAL_SDK_JNI',flush=True);r.call(0x136de70);result['original_sdk_jni_registration']='0x136de70, called by original JNI_OnLoad at 0x13153d0'
        sid=r.alloc(0x2f8);r.call(0xc5a6f0,sid)
        config=r.alloc(8);r.call(0x1397d20,config,r.string('supercell_id_config.json'))
        r.call(0x1398720,sid,config)
        result['delegate']=hex(r.read64(sid+0x20))
        script=r.session.create_script("""
const base=Process.getModuleByName('libg.so').base;
const attach=new NativeFunction(Process.getModuleByName('liboffline_art_host.so').getExportByName('attach_component_thread'),'int',[]);
rpc.exports={update(){attach();const owner=base.add(0x194b618).readPointer();try{new NativeFunction(base.add(0x8956c0),'void',['pointer','float'],{exceptions:'steal'})(owner,.016);return {ok:true};}catch(e){return {ok:false,error:e.toString(),offset:e.context?e.context.pc.sub(base).toString():null};}}};
""")
        script.load();result['hud_update']=script.exports_sync.update()
        result['battle_state_unchanged']=b.observe()==before
        if result['hud_update']['ok']:
            (ROOT/'android-runtime/native-hud-owner-probe.jpg').write_bytes(b.renderer.jpeg(step=0,wait=True))
    except Exception as e:result['error']=str(e)
    result['jni_lookups']=tracer.exports_sync.take()
    result['jni_runtime']=tracer.exports_sync.info()
    try:
        (ROOT/'android-runtime/hud-sdk-live-code.bin').write_bytes(bytes(r.mem_read(r.base+0x1390000,0x40000)))
    except Exception as exc:
        result['code_dump_error']=str(exc)
    (ROOT/'android-runtime/native-hud-owner-probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print('NATIVE_HUD_PROBE',json.dumps(result),flush=True)
    return result


if __name__ == '__main__':
    from serve_original_battle import Battle
    from probe_first_battle import SCENARIO
    from engine_runtime import OUT
    battle=Battle()
    try:
        scenario=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0]
        scenario['layout']=SCENARIO
        battle.create(scenario)
        probe_hud_owner(battle)
    finally:
        battle.stop()
