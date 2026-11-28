"""Verify native end-screen drawing, complete traces and resident resets."""
from copy import deepcopy
import gzip,hashlib,json,time,traceback
from engine_runtime import ROOT,OUT
from probe_first_battle import SCENARIO
from serve_original_battle import Battle

def verify(b):
 target=ROOT/'android-runtime/settlement-audit';target.mkdir(exist_ok=True)
 baseline=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0];baseline['layout']=SCENARIO
 defeat=deepcopy(baseline);defeat.update(id='settlement-defeat',army=[dict(baseline['army'][0],count=1)],actions=baseline['actions'][:1])
 cases=[(baseline,OUT/'matrix/baseline.run1.json.gz'),(defeat,None),(json.loads((OUT/'th11-comprehensive.json').read_text()),ROOT/'android-runtime/th11-loaded-headless-full.json.gz')]
 report={'passed':False,'official_client_reference':False,'cycles':[]}
 try:
  for scenario,reference_path in cases:
   b.create(scenario)
   while not b.frames[-1]['ended']:
    step=b.env.step_index
    assert step<16000,'Battle did not terminate'
    b.advance({'steps':120,'actions':[dict(a,offset=a['step']-step) for a in scenario['actions'] if step<=a['step']<step+120]})
   with b.lock:before=b.observe();frame_count=len(b.frames);commands=deepcopy(b.commands)
   reference=None
   if reference_path:
    reference=json.load(gzip.open(reference_path,'rt'))['frames']
    assert b.frames==reference,'Original combat trace changed'
   began=time.monotonic()
   while not b.stepper.exports_sync.inspect_settlement()['visible']:
    if b.error:raise RuntimeError(b.error)
    assert time.monotonic()-began<12,'Result did not appear'
    time.sleep(.05)
   # Original MovieClip timelines need real presentation time, independent of
   # the stopped logic clock. Let original stars, loot and troop list finish.
   time.sleep(8)
   with b.lock:
    if b.error:raise RuntimeError(b.error)
    b.image();native=b.stepper.exports_sync.inspect_settlement()
    assert b.observe()==before,'Result UI changed combat snapshot'
    assert len(b.frames)==len(b.packed_frames)==frame_count==b.env.step_index+1
    assert b.commands==commands,'Result UI generated combat commands'
    assert native['visible'] and native['vtable']=='0x17fc8f0' and native['branch']==1
    assert native['native_damage']==before['destruction'] and native['animation_time']>=7
    (target/(scenario['id']+'.jpg')).write_bytes(b.jpeg)
    report['cycles'].append({'scenario':scenario['id'],'step':b.env.step_index,'damage':before['destruction'],'native':native,'all_ticks_retained':True,'combat_unchanged_after_result':True,'complete_reference_frames_equal':len(reference) if reference else None,'resident_reset':b.creation_info['mode']})
    print('SETTLEMENT_CYCLE',json.dumps(report['cycles'][-1]),flush=True)
  report['passed']=True
 finally:
  report['source_sha256']={name:hashlib.sha256((ROOT/'native-engine-research'/name).read_bytes()).hexdigest() for name in ['native_scene_session.py','render_original_scene.py','native_visual_stepper.py','original_combat_hud.py','serve_original_battle.py','scenario_visual_resources.py','android_art_render_host.c','OfflineBattleHost.java']}
  (target/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
 return report

if __name__=='__main__':
 b=Battle()
 try:print(json.dumps(verify(b)),flush=True)
 finally:b.original_controls=False;b.stop()
