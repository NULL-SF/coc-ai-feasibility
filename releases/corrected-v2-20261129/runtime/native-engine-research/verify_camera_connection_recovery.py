"""Keep overview fixed and recover ambiguous network failures without replaying POSTs."""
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
        errors=[];posts=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:posts.append(r.post_data_json) if r.url.endswith('/api/camera') else None)
        await page.goto('http://127.0.0.1:8766/')
        await page.wait_for_function('frameMeta!==null && nativeCommit===null && !cameraBusy')
        assert await page.evaluate('overviewMode && identity(localView)')
        box=await page.locator('#viewport').bounding_box();x=box['x']+box['width']*.5;y=box['y']+box['height']*.5
        mark=len(posts)
        await page.evaluate('''()=>{const r=document.querySelector('#viewport').getBoundingClientRect();for(const ctrlKey of [false,true])document.querySelector('#viewport').dispatchEvent(new WheelEvent('wheel',{deltaY:-120,ctrlKey,clientX:r.x+r.width/2,clientY:r.y+r.height/2,cancelable:true}))}''')
        await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+80,y+20,steps=12);await page.mouse.up()
        await page.wait_for_timeout(350)
        assert len(posts)==mark and await page.evaluate('overviewMode && identity(localView)')
        cases=[]
        for kind in ('viewport','fit'):
            for applied in (False,True):
                mark=len(posts);failed_reads=0
                async def camera(route):
                    if applied:await route.fetch()
                    await route.abort('failed')
                async def state_read(route):
                    nonlocal failed_reads
                    if failed_reads<2:failed_reads+=1;await route.abort('failed')
                    else:await route.continue_()
                await page.route('**/api/camera',camera)
                await page.route('**/api/view-state',state_read)
                if kind=='viewport':await page.click('#zoomin')
                else:await page.click('#fit')
                await page.wait_for_function('cameraRecovery!==null',timeout=5000)
                await page.wait_for_function('cameraRecovery===null && frameMeta!==null && nativeCommit===null && !cameraBusy',timeout=15000)
                live=await asyncio.to_thread(api,'view-state')
                assert await page.evaluate('(s)=>frameMeta.battle_id===s.battle_id && frameMeta.camera_revision===s.camera_revision',live)
                assert len(posts)==mark+1,('POST replayed',kind,applied,len(posts)-mark)
                assert '视角已同步' in await page.locator('#status').inner_text()
                cases.append({'operation':kind,'server_applied_before_response_lost':applied,'camera_post_count':1,'recovered':True})
                await page.unroute('**/api/camera',camera);await page.unroute('**/api/view-state',state_read)
                # Explicit controls must still work following recovery.
                await page.click('#fit');await settled(page)
        # Exercise the create UI boundary without destroying the user's battle.
        async def create_reply(route):
            await route.fulfill(content_type='application/json',body=json.dumps(await asyncio.to_thread(api,'view-state')))
        await page.route('**/api/create',create_reply)
        await page.evaluate('create(false)')
        await page.wait_for_function('!creating && frameMeta!==null && nativeCommit===null && !cameraBusy')
        assert await page.evaluate('overviewMode && identity(localView)')
        await page.unroute('**/api/create',create_reply)
        # Detail mode enables dragging; returning to overview locks it again.
        await page.click('#zoomin');await settled(page)
        assert not await page.evaluate('overviewMode')
        mark=len(posts);await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+70,y+20,steps=12);await page.mouse.up();await settled(page)
        assert len(posts)==mark+1
        await page.click('#fit');await settled(page)
        after=await asyncio.to_thread(api,'state')
        assert before['battle_id']==after['battle_id'] and before['frame']==after['frame'] and before['commands']==after['commands']
        assert not errors,errors
        result={'passed':True,'default_overview':True,'plain_and_ctrl_wheel_no_camera_requests':True,'overview_drag_no_camera_requests':True,
            'explicit_detail_drag_and_fit_passed':True,'create_ui_default_overview_passed':True,'ambiguous_failure_cases':cases,'native_battle_unchanged':True,
            'browser_errors':errors,'source_sha256':{name:hashlib.sha256((ROOT/'visualization'/name).read_bytes()).hexdigest() for name in ['original.js','original.html']}}
        (ROOT/'android-runtime/camera-connection-recovery-verification.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
        await browser.close()

if __name__=='__main__':asyncio.run(main())
