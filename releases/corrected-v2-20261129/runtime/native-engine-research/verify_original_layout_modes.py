"""One TH11 browser fixture exercises original direction/mode context buttons."""
import argparse
import asyncio
import json
from engine_runtime import ROOT,OUT
from playwright.async_api import async_playwright


async def run(base):
    from full_configuration import prepare
    scenario=prepare(json.loads((OUT/'th11-original-controls.json').read_text()),11);checks=[]
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True,args=['--no-sandbox'])
        page=await browser.new_page(viewport={'width':1500,'height':1200});errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        async def api(path,data=None):
            response=await page.request.get(base+'/api/editor/'+path,timeout=150000) if data is None else await page.request.post(base+'/api/editor/'+path,data=data,timeout=150000)
            value=await response.json();assert response.ok,value;return value
        async def click(x,y):
            box=await page.locator('#view').bounding_box()
            await page.mouse.click(box['x']+x*box['width']/1280,box['y']+y*box['height']/720)
            await page.wait_for_timeout(250)
        async def select(data):
            objects=await api('objects')
            obj=next(o for o in objects if o['data']==data and o['bounds'][0]>=0 and o['bounds'][3]<590)
            for fraction in (.55,.7,.4):
                x=(obj['bounds'][0]+obj['bounds'][2])/2;y=obj['bounds'][1]+(obj['bounds'][3]-obj['bounds'][1])*fraction
                await click(x,y);controls=await api('controls')
                if controls['selected']==data and controls['visible']:return controls
            raise AssertionError(('Could not select native object',obj,controls))
        initial_battle=(await(await page.request.get(base+'/api/view-state')).json())['battle_id']
        for group,data,field in [('buildings',1000028,'aim_angle'),('buildings',1000021,'attack_mode'),
                                 ('buildings',1000027,'attack_mode'),('traps',12000008,'air_mode')]:
            await api('create',{'scenario':scenario})
            await page.goto(base+'/editor.html');await page.wait_for_function('window.editorLastFrame>0',timeout=20000)
            controls=await select(data)
            buttons=[b for b in controls['buttons'] if b['visible']]
            assert len(buttons)>=2,controls
            # Original contextual controls place Remove first and the native
            # Rotate / Mode action last for these four pinned object types.
            rect=buttons[-1]['bounds'];await click((rect[0]+rect[2])/2,(rect[1]+rect[3])/2)
            await page.screenshot(path=str(ROOT/f'android-runtime/editor-native-mode-{data}.png'),full_page=True)
            await click(1170,392);await click(760,450)
            await page.wait_for_function('state?.ready && !state.editing && !syncing',timeout=15000)
            result=await api('export')
            before=next(o for o in scenario['layout'][group] if o['data']==data)
            after=next(o for o in result['scenario']['layout'][group] if o['id']==before['id'])
            if field=='aim_angle':assert (after.get(field,0)-before.get(field,0))%360==45,(before,after)
            else:assert bool(after.get(field,False))!=bool(before.get(field,False)),(before,after)
            saved=(await(await page.request.get(base+'/api/configuration/saved')).json())['scenario']
            stored=next(o for o in saved['layout'][group] if o['id']==before['id'])
            assert stored[field]==after[field],(stored,after)
            assert (await(await page.request.get(base+'/api/view-state')).json())['battle_id']==initial_battle,'Saving a layout recreated combat'
            checks.append({'data':data,'field':field,'before':before.get(field,0),'after':after[field],
                           'native_layout_flags':result['native_layout_flags']})
            scenario=result['scenario']
            assert not await page.locator('#error').inner_text()
        # Hero flags share the original selection/context route; this test
        # proves that route, not every hero ownership/equipment combination.
        await api('create',{'scenario':scenario});await page.goto(base+'/editor.html')
        await page.wait_for_function('window.editorLastFrame>0',timeout=20000)
        flag=scenario['layout']['heroFlags'][0]['data'];hero_controls=await select(flag)
        assert hero_controls['buttons'],hero_controls
        rect=[b for b in hero_controls['buttons'] if b['visible']][-1]['bounds']
        await click((rect[0]+rect[2])/2,(rect[1]+rect[3])/2)
        await page.wait_for_timeout(500)
        await page.screenshot(path=str(ROOT/'android-runtime/editor-hero-popup.png'),full_page=True)
        # Pinned fixture: original popup offers the owned Queen and Warden.
        # Select Queen using the native view; the original callback swaps flags.
        await click(650,370)
        await click(1170,392);await click(760,450)
        await page.wait_for_function('state?.ready && !state.editing && !syncing',timeout=15000)
        hero_result=await api('export')
        before_flags=scenario['layout']['heroFlags'];after_flags=hero_result['scenario']['layout']['heroFlags']
        before_by_id={f['id']:f for f in before_flags};after_by_id={f['id']:f for f in after_flags}
        first=before_flags[0]['id']
        assert after_by_id[first]['m_defendingHero_0']==28000001,after_flags
        assert before_by_id[first]['m_defendingHero_0']==28000000,before_flags
        assert sorted(f['m_defendingHero_0'] for f in before_flags)==sorted(f['m_defendingHero_0'] for f in after_flags)
        assert hero_result['native_layout_flags']==0
        assert not errors,errors
        report={'passed':True,'native_mode_changes':checks,'hero_flag_context_verified':True,'native_hero_popup_swap_saved':True,
                'browser_errors':errors,'all_hero_combinations_verified':False}
        (ROOT/'android-runtime/original-layout-modes-verification.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True);await browser.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',default='http://127.0.0.1:8766')
    asyncio.run(run(parser.parse_args().base))
