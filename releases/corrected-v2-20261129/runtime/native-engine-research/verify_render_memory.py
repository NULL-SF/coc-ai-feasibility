"""Sustain real original hero rendering without advancing combat."""
import json
import subprocess
import time
from engine_runtime import ROOT


def run(b, frames=1200):
    adb=[str(ROOT/'android-runtime/sdk/platform-tools/adb'),'-s','emulator-5580']
    def memory():
        text=subprocess.check_output(adb+['shell','cat',f'/proc/{b.pid}/status'],text=True)
        return {k:int(line.split()[1]) for line in text.splitlines()
                if (k:=line.split(':',1)[0]) in ('VmRSS','VmSwap')}
    with b.lock:
        before_state=b.observe()
        for _ in range(200):b.image()
        initial=memory();started=time.monotonic();samples=[]
        for i in range(frames):
            b.image()
            if (i+1)%300==0:samples.append(dict(frames=i+1,**memory()))
        after=memory()
        assert b.observe()==before_state
    report={'passed':after['VmRSS']-initial['VmRSS']<32*1024 and after['VmSwap']==0,
            'pid':b.pid,'warmup_frames':200,'measured_frames':frames,
            'seconds':time.monotonic()-started,'initial_kb':initial,'final_kb':after,
            'samples':samples,'complete_combat_state_unchanged':True,
            'scope':f"Retained original scene {b.env.scenario.get('id')}; real Stage/GLES and JPEG; one finite run, not unlimited stability"}
    (ROOT/'android-runtime/render-memory-current.json').write_text(json.dumps(report,indent=2)+'\n')
    assert report['passed'],report
    print('RENDER_MEMORY_PASSED',json.dumps(report),flush=True)
    return report
