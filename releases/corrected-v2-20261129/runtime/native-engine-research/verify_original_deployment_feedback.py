"""Exercise native feedback through real card/world input with paused combat."""
import hashlib
import io
import json
import time
from PIL import Image
from engine_runtime import ROOT, OUT
from verify_original_controls import card_click, world_click


def run(b):
    b.create(json.loads((OUT/'th11-original-controls.json').read_text()))
    state=b.observe()
    baseline=Image.open(io.BytesIO(b.jpeg)).convert('RGB')
    card_click(b,4000006)  # Original Wizard card.
    time.sleep(.9)
    indicator=b.stepper.exports_sync.inspect_deployment_feedback(hex(b.game))['indicator']
    assert indicator['alpha']>0 and any(p['active'] for p in indicator['parts'])
    actual=Image.open(io.BytesIO(b.jpeg)).convert('RGB')
    # Exclude HUD and text. Red tint must exist in actual native JPEG output;
    # no browser overlay or synthesized geometry participates in this check.
    red_tinted=0
    for y in range(240,450):
        for x in range(300,980):
            r0,g0,_=baseline.getpixel((x,y));r1,g1,_=actual.getpixel((x,y))
            red_tinted+=(r1-g1)-(r0-g0)>5
    assert red_tinted>1000, red_tinted
    assert b.observe()==state and b.env.step_index==0 and not b.commands
    world_click(b,1,24)
    state=b.observe();step=b.env.step_index;commands=list(b.commands)
    world_click(b,24,24)
    posted=b.stepper.exports_sync.inspect_deployment_feedback(hex(b.game))
    assert posted['messages'] and all(m['duration']==3 for m in posted['messages'])
    (ROOT/'android-runtime/deployment-feedback-posted.jpg').write_bytes(b.jpeg)
    time.sleep(3.4)
    expired=b.stepper.exports_sync.inspect_deployment_feedback(hex(b.game))
    assert not expired['messages']
    assert b.observe()==state and b.env.step_index==step and b.commands==commands
    (ROOT/'android-runtime/deployment-feedback-expired.jpg').write_bytes(b.jpeg)
    # An idle interval must not prematurely expire the next newly posted text.
    time.sleep(4)
    world_click(b,24,24)
    assert b.stepper.exports_sync.inspect_deployment_feedback(hex(b.game))['messages']
    b.create(json.loads((OUT/'th11-original-controls.json').read_text()))
    assert not b.stepper.exports_sync.inspect_deployment_feedback(hex(b.game))['messages']
    report={'passed':True,'native_message_duration_seconds':3,'paused_messages_expire':True,
        'idle_then_new_message_survives':True,'resident_reset_clears_messages':True,
        'paused_combat_unchanged':True,'native_border_red_tinted_pixels':red_tinted,
        'native_indicator':indicator,'official_client_reference':False,
        'source_sha256':{name:hashlib.sha256((ROOT/'native-engine-research'/name).read_bytes()).hexdigest()
            for name in ['original_deployment_feedback.py','native_visual_stepper.py','serve_original_battle.py']}}
    (ROOT/'android-runtime/deployment-feedback-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('DEPLOYMENT_FEEDBACK_PASSED',red_tinted,flush=True)
    return report
