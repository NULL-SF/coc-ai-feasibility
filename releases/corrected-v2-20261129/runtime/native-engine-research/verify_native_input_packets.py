"""Native menu reclamation and ordered burst packets without lost AI ticks."""
import json
from engine_runtime import ROOT,OUT
from verify_original_controls import card,click,world_click

def run(b):
    b.create(json.loads((OUT/'th11-original-controls.json').read_text()))
    report={'passed':False,'official_client_reference':False}
    bounds=card(b,4000051)['bounds'];x1,y1,x2,y2=bounds
    click(b,(x1+x2)/2,y2-15)
    assert len(b.stepper.exports_sync.inspect_battle_windows())==1
    click(b,x2+55,y1-88)
    assert card(b,16000000)['kind']==4
    assert not b.stepper.exports_sync.inspect_battle_windows()
    report['selection_removes_closed_menu']=True
    c=card(b,16000000)['bounds'];click(b,(c[0]+c[2])/2,c[3]-15)
    c=card(b,28000002)['bounds'];click(b,(c[0]+c[2])/2,c[3]-15)
    windows=b.stepper.exports_sync.inspect_battle_windows()
    assert len(windows)==1 and not windows[0]['closing']
    report['second_menu_replaces_first']=True
    (ROOT/'android-runtime/native-input-menu-fixed.jpg').write_bytes(b.jpeg)
    # Resident reset must also reclaim a still-open native menu.
    b.create(json.loads((OUT/'th11-original-controls.json').read_text()))
    assert not b.stepper.exports_sync.inspect_battle_windows()
    report['reset_reclaims_native_menus']=True
    c=card(b,4000006)['bounds'];click(b,(c[0]+c[2])/2,(c[1]+c[3])/2)
    p=b.world_to_screen(b.projection(),{'x':1,'y':24})
    events=[]
    for _ in range(8):
        for kind in ('down','up'):
            events.append(dict(kind=kind,x=p['x'],y=p['y'],id=0,battle_id=b.battle_id,camera_revision=b.camera_revision))
    before=b.env.step_index
    result=b.touch_batch({'events':events})
    assert len(result['inputs'])==16
    assert len(b.commands)==8 and all(c['data']==4000006 and c['result']==0 for c in b.commands)
    assert b.env.step_index==before+8
    report['burst_commands']=b.commands.copy()
    report['all_ticks_retained']=len(b.frames)==len(b.packed_frames)==b.env.step_index+1
    report['passed']=True
    (ROOT/'android-runtime/native-input-packet-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('NATIVE_INPUT_PACKET_PASSED',json.dumps(report),flush=True)
    return report
