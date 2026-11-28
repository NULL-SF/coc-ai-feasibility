"""Full original combat traces with original HUD/input ticking and resident resets."""
import gzip
import hashlib
import json
import time
from engine_runtime import ROOT,OUT
from probe_first_battle import SCENARIO
from packed_battle_observations import PackedObservations


def verify(b):
    cases=[json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0],json.loads((OUT/'th11-comprehensive.json').read_text())]
    cases[0]['layout']=SCENARIO
    references=[OUT/'matrix/baseline.run1.json.gz',ROOT/'android-runtime/th11-loaded-headless-full.json.gz']
    result={'passed':False,'cycles':[],'official_client_reference':False,'all_ticks_retained':True}
    began=time.perf_counter()
    for scenario,path in zip(cases,references):
        reference=json.load(gzip.open(path,'rt'))['frames']
        b.create(scenario);assert b.original_controls
        assert b.frames[0]==reference[0]
        while not b.frames[-1]['ended']:
            step=b.env.step_index;count=min(120,len(reference)-1-step)
            assert count>0
            b.advance({'steps':count,'actions':[dict(a,offset=a['step']-step) for a in scenario['actions'] if step<=a['step']<step+count]})
        if b.frames!=reference:
            first=next(i for i,(x,y) in enumerate(zip(b.frames,reference)) if x!=y)
            (ROOT/'android-runtime/original-controls-reference-difference.json').write_text(json.dumps({'step':first,'actual':b.frames[first],'expected':reference[first],'commands':b.commands},indent=2))
            raise AssertionError(f'{scenario["id"]} differs at {first}')
        decoder=PackedObservations(b.stepper.exports_sync)
        for start in range(0,len(reference),120):
            count=min(120,len(reference)-start)
            assert decoder.decode(b''.join(b.packed_frames[start:start+count]),start-1,count)==reference[start:start+count]
        result['cycles'].append({'scenario':scenario['id'],'complete_frames_equal':len(reference),'binary_frames_equal':len(reference),'commands':len(b.commands),'pid':b.pid})
        print('ORIGINAL_CONTROLS_FULL_CYCLE',json.dumps(result['cycles'][-1]),flush=True)
    result.update(passed=True,seconds=time.perf_counter()-began,
                  source_sha256={p:hashlib.sha256((ROOT/'native-engine-research'/p).read_bytes()).hexdigest() for p in
                    ['native_scene_session.py','native_command_queue.py','native_command_observer.py','native_fast_observer.py','packed_battle_observations.py','serve_original_battle.py','render_original_scene.py','native_visual_stepper.py','original_combat_hud.py','original_combat_input.py','original_deployment_feedback.py','scenario_visual_resources.py','original_deployment_actions.py']})
    (ROOT/'android-runtime/original-controls-full-reference.json').write_text(json.dumps(result,indent=2)+'\n')
    print('ORIGINAL_CONTROLS_FULL_REFERENCE_PASSED',flush=True)
    return result
