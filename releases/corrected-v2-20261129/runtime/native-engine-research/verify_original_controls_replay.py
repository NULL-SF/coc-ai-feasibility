"""Replay captured original GUI commands through original backend constructors."""
import gzip
import hashlib
import json
from engine_runtime import ROOT
from original_battle_commands import queue
from packed_battle_observations import PackedObservations


def verify(b):
    source=json.load(gzip.open(ROOT/'android-runtime/original-controls-th11.json.gz','rt'))
    expected=source['frames'];commands=source['commands'];b.create(source['scenario'])
    assert b.frames[0]==expected[0]
    by_clock={}
    for c in commands:
        by_clock.setdefault(c['clock'],[]).append(c)
    while b.env.step_index<len(expected)-1:
        step=b.env.step_index
        for command in by_clock.get(step,[]):queue(b.env,command)
        boundary=min([s for s in by_clock if s>step]+[step+120,len(expected)-1])
        b.advance({'steps':boundary-step})
    if b.frames!=expected:
        first=next(i for i,(a,z) in enumerate(zip(b.frames,expected)) if a!=z)
        raise AssertionError('GUI/backend state difference at '+str(first))
    decoder=PackedObservations(b.stepper.exports_sync)
    for start in range(0,len(expected),120):
        size=min(120,len(expected)-start)
        assert decoder.decode(b''.join(b.packed_frames[start:start+size]),start-1,size)==expected[start:start+size]
    result={'passed':True,'complete_frames_equal':len(expected),'binary_frames_equal':len(expected),
            'captured_original_gui_commands':len(commands),'official_client_reference':False,
            'source_sha256':{name:hashlib.sha256((ROOT/'native-engine-research'/name).read_bytes()).hexdigest() for name in
                             ['original_battle_commands.py','native_visual_stepper.py','original_combat_hud.py','original_combat_input.py']}}
    (ROOT/'android-runtime/original-controls-replay-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('GUI_BACKEND_REPLAY',json.dumps(result),flush=True)
    return result
