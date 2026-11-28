"""Repeat complete native battles after whole original scene rebuilds."""
import gzip
import hashlib
import json
import subprocess
import time
from engine_runtime import ROOT,OUT
from serve_original_battle import Battle
from probe_first_battle import SCENARIO
from packed_battle_observations import PackedObservations


def verify(b):
    baseline=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0]
    baseline['layout']=SCENARIO
    large=json.loads((OUT/'th11-comprehensive.json').read_text())
    refs={
      'baseline':json.load(gzip.open(OUT/'matrix/baseline.run1.json.gz','rt'))['frames'],
      'th11-comprehensive':json.load(gzip.open(ROOT/'android-runtime/th11-loaded-headless-full.json.gz','rt'))['frames']}
    reports=[];pid=b.pid
    for scenario in [baseline,large,large,baseline]:
        old_id=b.battle_id;before=time.perf_counter();state=b.create(scenario);seconds=time.perf_counter()-before
        assert state['creation']['mode']=='resident' and b.pid==pid and b.battle_id!=old_id
        reference=refs[scenario['id']]
        assert b.frames[0]==reference[0]
        while not b.frames[-1]['ended']:
            step=b.env.step_index;count=min(120,len(reference)-1-step)
            assert count>0
            b.advance({'steps':count,'actions':[dict(a,offset=a['step']-step) for a in scenario['actions'] if step<=a['step']<step+count]})
        assert b.frames==reference
        decoder=PackedObservations(b.stepper.exports_sync)
        for start in range(0,len(reference),120):
            size=min(120,len(reference)-start)
            assert decoder.decode(b''.join(b.packed_frames[start:start+size]),start-1,size)==reference[start:start+size]
        report={'scenario':scenario['id'],'create_seconds':seconds,'pid':pid,'complete_frames_equal':len(reference),
                'binary_frames_equal':len(reference),'accepted_commands':len(b.commands),'creation':state['creation'],'stages':b.loading['events']}
        reports.append(report);print('RESIDENT_CYCLE',json.dumps(report),flush=True)
    result={'passed':True,'cycles':reports,'same_process':True,'all_ticks_retained':True,
        'total_complete_frames_equal':sum(x['complete_frames_equal'] for x in reports),
        'original_game_destructor':'0xbf0940','original_game_constructor':'0xbf0390',
        'clock_or_rng_patched':False,'official_client_reference':False,
        'source_sha256':{name:hashlib.sha256((ROOT/'native-engine-research'/name).read_bytes()).hexdigest() for name in ['serve_original_battle.py','resident_original_scene.py','native_scene_battle.py','original_scene_resources.py','native_visual_stepper.py','native_fast_observer.py']}}
    (ROOT/'android-runtime/resident-lifecycle-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('RESIDENT_LIFECYCLE_PASSED',flush=True)
    return result


if __name__=='__main__':
    b=Battle()
    try:
        case=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0];case['layout']=SCENARIO;b.create(case)
        verify(b)
    finally:b.stop()
