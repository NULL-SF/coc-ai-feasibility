"""Real browser/native editor: drag, confirmation, save, reload and discard."""
import argparse
import asyncio
from copy import deepcopy
import json
from engine_runtime import ROOT
from playwright.async_api import async_playwright


async def run(base):
    checks=[]
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True,args=['--no-sandbox'])
        page=await browser.new_page(viewport={'width':1500,'height':1200})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        async def api(path,data=None,accepted=True):
            response=await page.request.get(base+'/api/editor/'+path,timeout=150000) if data is None else await page.request.post(base+'/api/editor/'+path,data=data,timeout=150000)
            value=await response.json()
            if accepted:assert response.ok,value
            return response,value
        await page.goto(base+'/editor.html')
        fixture=(await (await page.request.get(base+'/api/scenario')).json())['scenario']
        _,created=await api('create',{'scenario':fixture})
        await page.goto(base+'/editor.html?session='+created['battle_id'])
        await page.wait_for_function('window.editorLastFrame>0',timeout=150000)
        # The native camera/world entrance animates on a cold editor. A first
        # video frame is not evidence that its screen coordinates have settled.
        await page.wait_for_timeout(1500)
        async def click(x,y):
            rect=await page.locator('#view').bounding_box()
            await page.mouse.click(rect['x']+x*rect['width']/1280,rect['y']+y*rect['height']/720)
            await page.wait_for_timeout(250)
        async def move_townhall(target):
            _,objects=await api('objects');th=next(o for o in objects if o['data']==1000001)
            x=(th['bounds'][0]+th['bounds'][2])/2;y=(th['bounds'][1]+th['bounds'][3])/2+3
            rect=await page.locator('#view').bounding_box()
            def point(px,py):return rect['x']+px*rect['width']/1280,rect['y']+py*rect['height']/720
            _,projection=await api('projection')
            from serve_original_battle import Battle
            # Derive a displacement using original camera projection, not a
            # pixel offset whose tile destination changes with native zoom.
            anchor=(23,23) if 'exp_ver' not in fixture['layout'] else (fixture['layout']['buildings'][0]['x'],fixture['layout']['buildings'][0]['y'])
            if target==(23,23):anchor=(9,37)
            start=Battle.world_to_screen(projection['points'],{'x':anchor[0],'y':anchor[1]})
            end=Battle.world_to_screen(projection['points'],{'x':target[0],'y':target[1]})
            dx,dy=end['x']-start['x'],end['y']-start['y']
            await page.mouse.click(*point(x,y));await page.wait_for_timeout(100)
            await page.mouse.move(*point(x,y));await page.mouse.down();await page.wait_for_timeout(80)
            await page.mouse.move(*point(x+dx,y+dy),steps=14);await page.wait_for_timeout(100);await page.mouse.up();await page.wait_for_timeout(500)
        _,before=await api('state');assert before['ready'] and before['editing'],before
        response,value=await api('export',accepted=False)
        assert response.status==400;checks.append('unsaved export refused')
        await move_townhall((9,37))
        await page.screenshot(path=str(ROOT/'android-runtime/editor-browser-drag.png'),full_page=True)
        await click(1170,392);await page.wait_for_timeout(200)
        await page.screenshot(path=str(ROOT/'android-runtime/editor-browser-confirm.png'),full_page=True)
        await click(760,450)
        await page.wait_for_function('state && !state.editing && state.ready',timeout=15000)
        _,saved=await api('export')
        th=next(o for o in saved['scenario']['layout']['buildings'] if o['data']==1000001)
        assert (th['x'],th['y'])==(9,37),th
        assert saved['native_layout_flags']==0 and saved['constraints']['known_bounds_passed'],saved['constraints']
        assert saved['scenario']['layout']['exp_ver']==2
        (ROOT/'android-runtime/editor-browser-saved-scenario.json').write_text(json.dumps(saved['scenario'],indent=2)+'\n')
        checks.append('native drag and Save/Okay committed new coordinates')
        # Reenter through the actual native LayoutsWindow, not a host reset.
        await click(435,666)
        await page.wait_for_function('state?.ready && state.editing',timeout=15000)
        await page.screenshot(path=str(ROOT/'android-runtime/editor-native-reentered.png'),full_page=True)
        await move_townhall((23,23))
        await click(1170,451);await click(760,450)
        await page.wait_for_function('state?.ready && !state.editing',timeout=15000)
        _,reentered=await api('export')
        reentered_th=next(o for o in reentered['scenario']['layout']['buildings'] if o['data']==1000001)
        assert (reentered_th['x'],reentered_th['y'])==(th['x'],th['y'])
        checks.append('native LayoutsWindow Edit layout reentry and Cancel preserve committed coordinates')
        # Reuse the native process and GPU/resource cache, now loading the
        # actual original serialized version instead of the unversioned fixture.
        _,reloaded=await api('create',{'scenario':saved['scenario']})
        assert reloaded['ready'] and reloaded['editing'],reloaded
        await page.goto(base+'/editor.html?session='+reloaded['battle_id'])
        await page.wait_for_function('(id)=>state?.battle_id===id',arg=reloaded['battle_id'],timeout=15000)
        await page.wait_for_timeout(800)
        await move_townhall((23,23))
        await click(1170,451);await page.wait_for_timeout(200);await click(760,450)
        await page.wait_for_function('state && !state.editing && state.ready',timeout=15000)
        _,discarded=await api('export')
        after=next(o for o in discarded['scenario']['layout']['buildings'] if o['data']==1000001)
        assert (after['x'],after['y'])==(th['x'],th['y']),(th,after)
        checks.append('native Cancel/Okay discarded draft after resident reload')
        bad=deepcopy(saved['scenario']);next(o for o in bad['layout']['buildings'] if o['data']==1000001)['lvl']=4;bad['defender']['town_hall_lvl']=4
        response,value=await api('create',{'scenario':bad},accepted=False)
        assert response.status==400
        _,current=await api('state');assert current['battle_id']==reloaded['battle_id'] and not current['error'],current
        checks.append('invalid TH5 configuration refused without resetting editor')
        assert not errors,errors
        await page.screenshot(path=str(ROOT/'android-runtime/editor-browser-final.png'),full_page=True)
        result={'passed':True,'checks':checks,'saved_townhall':th,'discarded_townhall':after,
                'browser_errors':errors,'fully_verified':False,'training_started':False}
        (ROOT/'android-runtime/original-layout-editor-verification.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
        await browser.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',default='http://127.0.0.1:8766')
    asyncio.run(run(parser.parse_args().base))
