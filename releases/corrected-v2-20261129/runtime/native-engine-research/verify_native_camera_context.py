"""Verify recovered contextual-HUD update and native camera constraints."""
import json,struct
from engine_runtime import ROOT,OUT

def run(b):
    b.create(json.loads((OUT/'th11-original-controls.json').read_text()))
    initial=b.observe();camera=b.runtime.read64(b.game+0x1a8)
    limits=lambda:struct.unpack('<ff',b.runtime.mem_read(camera+0x14c,8))
    checks=[]
    for request in [dict(op='fit'),dict(op='move',factor=.5),dict(op='move',factor=1.25),dict(op='move',dx=2000,dy=1000),dict(op='fit')]:
        result=b.camera(request)['camera'];maximum,minimum=limits()
        assert minimum-1e-5<=result['zoom']<=maximum+1e-5,(result,minimum,maximum)
        assert b.observe()==initial
        checks.append(dict(request=request,result=result,minimum=minimum,maximum=maximum))
    inspection=b.runtime.session.create_script("""const base=Process.getModuleByName('libg.so').base;rpc.exports={visible(){return base.add(0x194b618).readPointer().add(0x130).readPointer().add(8).readU8();}};""")
    inspection.load();assert inspection.exports_sync.visible()==0;inspection.unload()
    (ROOT/'android-runtime/native-camera-context-fixed.jpg').write_bytes(b.jpeg)
    b.advance({'steps':30});last=b.renderer.draw.exports_sync.camera(hex(b.game),None)
    assert abs(last['zoom']-checks[-1]['result']['zoom'])<1e-5
    assert len(b.frames)==len(b.packed_frames)==31
    report=dict(passed=True,camera_checks=checks,contextual_panel_hidden_by_native_update=True,
        camera_stable_after_30_ticks=True,all_ticks_retained=True,official_client_reference=False)
    (ROOT/'android-runtime/native-camera-context-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('NATIVE_CAMERA_CONTEXT_PASSED',flush=True)
    b.create(json.loads((OUT/'th11-original-controls.json').read_text()))
    return report
