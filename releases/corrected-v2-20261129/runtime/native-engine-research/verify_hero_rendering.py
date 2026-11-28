"""Verify actual native hero atlas pixels, beyond successful combat commands.

run(b) uses an isolated visual Battle. The hook only reads framebuffers and
native view/atlas bounds; it is unloaded before returning or raising.
"""
import hashlib
import json
import time
from engine_runtime import ROOT, OUT


def run(b):
    scenario = json.loads((OUT/'th11-original-controls.json').read_text())
    b.create(scenario)
    hook = b.runtime.session.create_script((ROOT/'native-engine-research/diagnostics/inspect_hero_pixels.js').read_text())
    hook.load()
    report = {'passed': False, 'official_client_reference': False,
              'scope': 'TH11 default King/Queen/Warden; attacker and defender native atlas pixels',
              'checkpoints': []}
    target = ROOT/'android-runtime/hero-render-audit'
    target.mkdir(exist_ok=True)
    try:
        for steps, actions, name in [
            (60, [{'kind':'hero','data':data,'x':0,'y':y,'offset':i}
                  for i,(data,y) in enumerate([(28000000,15),(28000001,24),(28000002,33)])], 'deployed'),
            (120, [], 'moving'),
            (60, [{'kind':'ability','data':data,'offset':i}
                  for i,data in enumerate([28000000,28000001,28000002])], 'abilities'),
        ]:
            hook.exports_sync.reset()
            b.advance({'steps':steps, 'actions':actions})
            # Render-only requests must preserve every combat field and tick.
            state = b.observe()
            b.image()
            assert b.observe() == state
            captured = hook.exports_sync.result()
            began=time.monotonic()
            while any(not h['pixels'] or h['pixels']['colored']<=10 for h in captured['heroes']):
                assert time.monotonic()-began < 4, (name,captured['heroes'])
                time.sleep(.05)
                # Normal paused presentation runs without advancing combat.
                captured=hook.exports_sync.result()
            heroes = captured['heroes']
            assert len(heroes) == 6, (name, heroes)
            for hero in heroes:
                assert hero['pixels'] and hero['pixels']['colored'] > 10, (name, hero)
            assert all(c['result']==0 for c in b.commands)
            assert len(b.frames)==len(b.packed_frames)==b.env.step_index+1
            (target/(name+'.jpg')).write_bytes(b.jpeg)
            report['checkpoints'].append({'name':name,'step':b.env.step_index,
                'heroes':heroes,'image':str((target/(name+'.jpg')).relative_to(ROOT)),
                'render_only_preserves_combat':True,
                'presentation_settle_seconds':time.monotonic()-began})
        report.update(passed=True, all_ticks_retained=True, commands=b.commands,
            source_sha256={name:hashlib.sha256((ROOT/'native-engine-research'/name).read_bytes()).hexdigest()
                for name in ['native_scene_session.py','render_original_scene.py','native_visual_stepper.py']})
    finally:
        hook.unload()
        (target/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('HERO_RENDERING_PASSED',flush=True)
    return report


def run_home_catalog(b):
    """One compact rendering fixture; explicitly not an official legal TH11 army."""
    from original_data_catalog import catalog
    from audit_feature_coverage import category
    from copy import deepcopy
    heroes=[m for m in catalog('heroes').values() if category('heroes',m)=='home_hero'][3:]
    scenario=deepcopy(json.loads((OUT/'th11-original-controls.json').read_text()))
    scenario.update(id='home-hero-render-catalog',title='Home hero rendering fixture; not official army legality',
                    heroes=[{'data':m['id'],'level':1,'count':1} for m in heroes],actions=[])
    for owner in ('attacker',):
        avatar=scenario[owner]
        for key in list(avatar):
            if key.startswith('character_item'):del avatar[key]
        avatar.update(hero_states=[{'id':m['id'],'cnt':3} for m in heroes],
                      hero_upgrade=[{'id':m['id'],'cnt':0} for m in heroes],
                      home_village_hero_line_up=[m['id'] for m in heroes])
    b.create(scenario)
    b.camera({'op':'fit'})
    hook=b.runtime.session.create_script((ROOT/'native-engine-research/diagnostics/inspect_hero_pixels.js').read_text());hook.load()
    report={'passed':False,'official_client_reference':False,'official_army_legality':False,
            'scope':'Royal Champion/Minion Prince/Dragon Duke default bodies at level 1, plus three classic defenders; no all-skins/equipment proof'}
    target=ROOT/'android-runtime/hero-render-audit'
    try:
        b.advance({'steps':60,'actions':[{'kind':'hero','data':m['id'],'x':0,'y':8+i*6,'offset':i}
                                       for i,m in enumerate(heroes)]})
        started=time.monotonic()
        while True:
            result=hook.exports_sync.result()
            if len(result['heroes'])==len(heroes)+3 and all(h['pixels'] and h['pixels']['colored']>10 for h in result['heroes']):break
            assert time.monotonic()-started<6,result
            time.sleep(.05)
        assert all(c['result']==0 for c in b.commands),b.commands
        report.update(passed=True,heroes=result['heroes'],commands=b.commands,
                      levels=[{'data':m['id'],'level':1} for m in heroes],
                      all_ticks_retained=len(b.frames)==len(b.packed_frames)==b.env.step_index+1)
        (target/'home-catalog.jpg').write_bytes(b.jpeg)
    finally:
        hook.unload();(target/'home-catalog-verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('HOME_HERO_CATALOG_RENDER_PASSED',flush=True)
    return report
