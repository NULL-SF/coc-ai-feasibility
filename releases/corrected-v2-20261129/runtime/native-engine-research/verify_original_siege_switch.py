"""Original change-troops popup, CC selection, and backend special commands."""
import json
from engine_runtime import ROOT,OUT
from verify_original_controls import card,click,world_click

def run(b):
    scenario=json.loads((OUT/'th11-original-controls.json').read_text())
    report={'passed':False,'official_client_reference':False}
    b.create(scenario)
    c=card(b,4000051);x1,y1,x2,y2=c['bounds']
    click(b,(x1+x2)/2,y2-15)
    (ROOT/'android-runtime/original-siege-switch.jpg').write_bytes(b.jpeg)
    # Bounds above position the original popup relative to its original card.
    click(b,x2+55,y1-88)
    assert card(b,16000000)['kind']==4
    world_click(b,1,24)
    assert b.commands[-1]['command_type']==7853 and b.commands[-1]['result']==0
    report['native_popup_cc_command']=b.commands[-1]
    b.advance({'steps':120})
    assert sum(e['kind']==1 and e['data']==4000000 for e in b.frames[-1]['entities'])==5
    report['native_popup_cc_troops']=5
    b.create(scenario)
    b.advance({'steps':1,'actions':[{'kind':'siege','data':4000051,'source':'donated','slot':0,'x':1,'y':24}]})
    b.advance({'steps':121,'actions':[{'kind':'unload','data':4000051}]})
    assert [c['result'] for c in b.commands]==[0,0]
    assert sum(e['kind']==1 and e['data']==4000000 for e in b.frames[-1]['entities'])==5
    report['backend_commands']=b.commands.copy()
    report.update(passed=True,all_ticks_retained=len(b.frames)==len(b.packed_frames)==b.env.step_index+1)
    (ROOT/'android-runtime/original-siege-switch-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ORIGINAL_SIEGE_SWITCH_PASSED',json.dumps(report),flush=True)
    return report
