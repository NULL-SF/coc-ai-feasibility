"""Complete TH11 battle with original UI siege/CC and scheduled original army."""
import gzip
import hashlib
import json
from engine_runtime import ROOT,OUT
from verify_original_controls import card_click,world_click

def run(b):
    scenario=json.loads((OUT/'th11-original-controls.json').read_text())
    b.create(scenario)
    card_click(b,4000051);world_click(b,1,24)
    card_click(b,4000051)
    assert [c['result'] for c in b.commands]==[0,0]
    start=b.env.step_index
    while not b.frames[-1]['ended']:
        step=b.env.step_index
        actions=[dict(a,offset=a['step']+start-step) for a in scenario['actions'] if step<=a['step']+start<step+120]
        b.advance({'steps':120,'actions':actions})
        assert b.env.step_index<20000
    report={'passed':True,'official_client_reference':False,'step':b.env.step_index,'destruction':b.frames[-1]['destruction'],
            'native_ui_initial_commands':b.commands[:2], 'commands':len(b.commands),
            'all_commands_accepted':all(c['result']==0 for c in b.commands),
            'all_ticks_retained':len(b.frames)==len(b.packed_frames)==b.env.step_index+1,
            'scope':'Complete original-component TH11 with donated Wrecker, active unload, troops/spells/three heroes and defender configuration; not independent official reference'}
    assert report['all_commands_accepted'] and report['all_ticks_retained']
    report['source_sha256']={p:hashlib.sha256((ROOT/'native-engine-research'/p).read_bytes()).hexdigest() for p in ['serve_original_battle.py','native_visual_stepper.py','original_combat_input.py','original_combat_hud.py']}
    with gzip.open(ROOT/'android-runtime/original-controls-combined-th11.json.gz','wt') as out:
        json.dump({'scenario':scenario,'frames':b.frames,'commands':b.commands},out,separators=(',',':'))
    (ROOT/'android-runtime/original-controls-combined-th11.jpg').write_bytes(b.jpeg)
    (ROOT/'android-runtime/original-controls-combined-th11.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ORIGINAL_CONTROLS_COMBINED_PASSED',json.dumps(report),flush=True)
    return report
