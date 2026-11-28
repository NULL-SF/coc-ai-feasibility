"""Actual native placement colors, modal coverage and message expiry via browser.

Read-only native diagnostics accompany screenshots; this is not an official
client pixel-equivalence claim. The active committed layout is backed up and
restored; drafts are never exported as committed data.
"""
import argparse
import asyncio
import json
from pathlib import Path
import frida
from PIL import Image
from engine_runtime import ROOT
from full_configuration import prepare
from original_layout_hud import SOURCE
from original_data_catalog import record,level_value
from serve_original_battle import Battle
from playwright.async_api import async_playwright

BASE='http://127.0.0.1:8766'
OUT=ROOT/'android-runtime/editor-fidelity-audit'

async def main(restore_scenario=None):
    OUT.mkdir(exist_ok=True)
    results=[];errors=[]
    async with async_playwright() as pw:
        browser=await pw.chromium.launch(args=['--no-sandbox'])
        page=await browser.new_page(viewport={'width':1500,'height':1100})
        page.on('pageerror',lambda e:errors.append(str(e)))
        async def api(path,data=None):
            r=await page.request.get(BASE+'/api/editor/'+path,timeout=180000) if data is None else await page.request.post(BASE+'/api/editor/'+path,data=data,timeout=180000)
            v=await r.json();assert r.ok,v;return v
        async def load(s):
            st=await api('create',{'scenario':s})
            await page.goto(BASE+'/editor.html?session='+st['battle_id'])
            await page.wait_for_function('state?.ready && frameMeta!==null && inputToken!==null',timeout=60000)
            await page.click('#fit')
            await page.wait_for_function('!cameraBusy && !sending && frameMeta.camera_revision===state.camera_revision')
            await page.wait_for_timeout(700)
            return st
        async def click(x,y):
            box=await page.locator('#view').bounding_box()
            await page.mouse.click(box['x']+x*box['width']/1280,box['y']+y*box['height']/720)
            await page.wait_for_timeout(350)
        async def cancel():
            await click(1170,451);await click(760,450)
            await page.wait_for_function('!state.editing',timeout=15000)
        if restore_scenario:
            value=json.loads(Path(restore_scenario).read_text());backup=value.get('scenario',value)
        else:
            r=await page.request.get(BASE+'/api/editor/export');value=await r.json()
            assert r.ok,'Save or cancel the current editor draft before running this fixture test'
            backup=value['scenario']
        (OUT/'test-backup.json').write_text(json.dumps(backup,indent=2)+'\n')
        try:
            for th,data,group in [(6,1000001,'buildings'),(11,1000008,'buildings'),(18,12000000,'traps')]:
                scenario=prepare(backup,th)
                await load(scenario)
                pid=json.loads((ROOT/'android-runtime/current-art-component.json').read_text())['pid']
                session=frida.get_device_manager().add_remote_device('127.0.0.1:27043').attach(pid)
                probe=session.create_script(SOURCE);probe.load()
                try:
                    objects=await api('objects')
                    candidates=[o for o in objects if o['data']==data and 0<o['bounds'][0] and o['bounds'][2]<1050 and -50<o['bounds'][1] and 15<o['bounds'][3]<570]
                    assert candidates,('No visible target',th,data)
                    obj=candidates[0]
                    raw=next(o for o in scenario['layout'][group] if o['id']==obj['id'])
                    x=(obj['bounds'][0]+obj['bounds'][2])/2;y=(obj['bounds'][1]+obj['bounds'][3])/2+3
                    box=await page.locator('#view').bounding_box()
                    def point(px,py):return box['x']+px*box['width']/1280,box['y']+py*box['height']/720
                    projection=await api('projection')
                    start=Battle.world_to_screen(projection['points'],raw)
                    overlap_object=next(o for o in objects if o['kind']==0 and o['id']!=raw['id'] and int(level_value(record('buildings',o['data']),0,'Width','1'))>=3 and int(level_value(record('buildings',o['data']),0,'Width','1'))!=int(level_value(record(group,raw['data']),0,'Width','1')) and 150<o['bounds'][1] and o['bounds'][3]<500 and o['bounds'][2]<1000)
                    overlap=next(o for o in scenario['layout']['buildings'] if o['id']==overlap_object['id'])
                    # Repeat selection/drag through the real canvas, inspecting
                    # what native input selected rather than assuming a click hit.
                    await click(x,y)
                    assert (await api('controls'))['selected']==data,(th,data,await api('controls'))
                    await page.mouse.move(*point(x,y));await page.mouse.down();await page.wait_for_timeout(100)
                    observations=[]
                    targets=[('overlap',overlap,False),('free',{'x':23,'y':30},True),('boundary',{'x':0,'y':24},False),('free-again',{'x':23,'y':30},True)]
                    if th==6:
                        camp=next(o for o in scenario['layout']['buildings'] if o['data']==1000000)
                        targets[1:1]=[('same-size-swap',camp,True)]
                    for name,target,legal in targets:
                        end=Battle.world_to_screen(projection['points'],target)
                        await page.mouse.move(*point(x+end['x']-start['x'],y+end['y']-start['y']),steps=16)
                        await page.wait_for_timeout(450)
                        observed=probe.exports_sync.inspect_presentation()['placement']
                        assert observed is not None,(th,name,'Missing native placement handler')
                        assert observed['legal']==legal,(th,name,target,raw,observed)
                        expected=[0,255,0] if legal else [255,0,0]
                        assert observed['colors'] and all(c==expected for c in observed['colors']),(th,name,observed)
                        path=OUT/f'th{th}-{name}.png';await page.locator('#view').screenshot(path=str(path))
                        observations.append({'target':name,**observed})
                    await page.mouse.up();await page.wait_for_timeout(400)
                    await cancel()
                    saved=await api('export')
                    after=next(o for o in saved['scenario']['layout'][group] if o['id']==raw['id'])
                    assert (after['x'],after['y'])==(raw['x'],raw['y']),(raw,after)
                    for category in ('buildings','traps','heroFlags'):
                        positions=lambda layout:sorted((o['id'],o['x'],o['y']) for o in layout[category])
                        assert positions(saved['scenario']['layout'])==positions(scenario['layout']),category
                    view=probe.exports_sync.inspect_presentation()
                    assert view['windows'] and all(w['backdrop']==[0,0,1280,720] for w in view['windows'] if w['visible']),view
                    await page.locator('#view').screenshot(path=str(OUT/f'th{th}-window.png'))
                    im=Image.open(OUT/f'th{th}-window.png').convert('RGB')
                    # Previously this native background hole exposed green trees
                    # and the Move All button at the upper right of the dialog.
                    assert max(im.getpixel((int(im.width*.82),int(im.height*.15))))<25
                    if th==6:
                        await click(1060,370)
                        assert probe.exports_sync.inspect_presentation()['messages']>0
                        for _ in range(30):
                            if probe.exports_sync.inspect_presentation()['messages']==0:break
                            await page.wait_for_timeout(400)
                        assert probe.exports_sync.inspect_presentation()['messages']==0,'Native warning did not expire'
                        for x,y in [(810,135),(450,135),(630,380),(250,370)]:
                            await click(x,y)
                            assert all(w['backdrop']==[0,0,1280,720] for w in probe.exports_sync.inspect_presentation()['windows'] if w['visible'])
                        await page.locator('#view').screenshot(path=str(OUT/'th6-window-tabs.png'))
                        await click(435,666);await page.wait_for_function('state.editing')
                        await cancel()
                    results.append({'townhall':th,'data':data,'placement':observations,'cancel_preserved_position':True,'native_backdrop_full_surface':True})
                    print('PASS',th,data,flush=True)
                finally:
                    probe.unload();session.detach()
            assert not errors,errors
            result={'passed':True,'cases':results,'native_messages_expired':True,'browser_errors':errors,'official_client_equivalence_verified':False}
            (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
        except Exception as error:
            (OUT/'verification.json').write_text(json.dumps({'passed':False,'cases':results,'error':str(error)},indent=2)+'\n')
            raise
        finally:
            # Restore the user's committed village even when a check fails.
            await load(backup)
            await cancel()
            await browser.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--restore-scenario',help='Explicit scenario to restore instead of the active committed editor layout')
    asyncio.run(main(parser.parse_args().restore_scenario))
