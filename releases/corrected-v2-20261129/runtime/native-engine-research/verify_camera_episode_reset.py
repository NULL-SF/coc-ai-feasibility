"""Browser regression for episode-local camera revisions and stale HTTP responses.

Episode changes are simulated at the UI boundary; the live battle is preserved.
Actual native camera controls are exercised without advancing combat.
"""
import asyncio
import hashlib
import json
from playwright.async_api import async_playwright
from verify_remote_frontend import api,settled
from engine_runtime import ROOT

async def main():
    before=await asyncio.to_thread(api,'state')
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True)
        page=await browser.new_page(viewport={'width':1600,'height':1100})
        errors=[];failures=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('response',lambda r:failures.append(r.status) if r.url.endswith('/api/camera') and r.status>=400 else None)
        await page.goto('http://127.0.0.1:8766/')
        await page.wait_for_function('frameMeta!==null')
        # Model a previous episode with a larger revision than the new episode.
        await page.evaluate('''()=>{const old=structuredClone(state);old.battle_id='previous-episode';show(old);frameMeta={battle_id:old.battle_id,camera_revision:999,camera:old.camera};localView={scale:1.5,dx:100,dy:50};nativeCommit={base:999,ack:null};cameraBusy=true;cameraPending={op:'fit'}}''')
        await page.evaluate('(s)=>show(s)',before)
        assert await page.evaluate('frameMeta===null && nativeCommit===null && !cameraBusy && cameraPending===null && identity(localView)')
        await page.evaluate('void startStream()')
        await page.wait_for_function('frameMeta!==null && frameMeta.battle_id===state.battle_id && frameMeta.camera_revision===state.camera_revision')
        print('Previous-episode revision 999 correctly cleared; new frame displayed',flush=True)
        # Delayed callbacks from old camera requests must not overwrite the next
        # episode's active commit, for both success and failure responses.
        stale_checks=[]
        for operation in ('fit','viewport'):
            for success in (True,False):
                arrived=asyncio.Event();release=asyncio.Event()
                async def intercept(route):
                    arrived.set();await release.wait()
                    await route.fulfill(status=200 if success else 400,content_type='application/json',body=json.dumps(dict(before,camera_revision=123,applied_transform={'scale':1,'dx':0,'dy':0}) if success else {'error':'old request failed'}))
                await page.route('**/api/camera',intercept)
                if operation=='fit':await page.evaluate("void cameraChange({op:'fit'})")
                else:await page.evaluate('localView={scale:1.2,dx:0,dy:0};void commitView()')
                await asyncio.wait_for(arrived.wait(),5)
                await page.evaluate("stopStream();resetView();nativeCommit={marker:'next-episode',ack:null};cameraBusy=true")
                release.set();await page.wait_for_timeout(300)
                assert await page.evaluate("nativeCommit?.marker==='next-episode' && nativeCommit.ack===null && cameraBusy")
                stale_checks.append({'operation':operation,'success_response':success,'preserved_new_commit':True})
                await page.unroute('**/api/camera',intercept)
                await page.evaluate('resetView();void startStream()')
                await page.wait_for_function('frameMeta!==null')
        failures.clear()
        cdp=await page.context.new_cdp_session(page);await cdp.send('Network.enable')
        await cdp.send('Network.emulateNetworkConditions',{'offline':False,'latency':120,'downloadThroughput':625000,'uploadThroughput':250000})
        # Hold acknowledgements while further input arrives, reproducing overlap.
        async def slow_ack(route):
            response=await route.fetch();await asyncio.sleep(.2);await route.fulfill(response=response)
        await page.route('**/api/camera',slow_ack)
        box=await page.locator('#viewport').bounding_box();x=box['x']+box['width']*.6;y=box['y']+box['height']*.5
        await page.mouse.move(x,y)
        for i in range(24):
            await page.click('#zoomin' if i%4<2 else '#zoomout');await page.wait_for_timeout(45)
        await settled(page)
        await page.evaluate("void cameraChange({op:'fit'})")
        await page.click('#zoomin');await page.wait_for_timeout(180);await page.click('#zoomout')
        await settled(page)
        for _ in range(3):
            await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+70,y+20,steps=12);await page.mouse.up();await page.wait_for_timeout(50)
        await settled(page)
        assert not failures,failures
        assert not errors,errors
        assert '视角同步失败' not in await page.locator('#status').inner_text()
        after=await asyncio.to_thread(api,'state')
        assert before['battle_id']==after['battle_id'] and before['frame']==after['frame']
        assert before['commands']==after['commands']
        await page.screenshot(path=str(ROOT/'android-runtime/camera-reset-regression.png'),full_page=True)
        result={'passed':True,'scope':'UI episode replacement simulated, real native camera requests, unchanged live battle',
            'previous_revision_tested':999,'stale_response_checks':stale_checks,'button_zoom_events':26,
            'drag_gestures':3,'network_latency_ms':120,'additional_ack_delay_ms':200,
            'native_state_and_commands_unchanged':True,'camera_http_failures':failures,'browser_errors':errors,
            'frontend_sha256':hashlib.sha256((ROOT/'visualization/original.js').read_bytes()).hexdigest()}
        (ROOT/'android-runtime/camera-episode-reset-verification.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
        await browser.close()

if __name__=='__main__':asyncio.run(main())
