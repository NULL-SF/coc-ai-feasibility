"""Exercise original UI through the actual browser and HTTP pointer adapter."""
import asyncio
import json
import os
import urllib.request
from playwright.async_api import async_playwright
from engine_runtime import ROOT

BASE=os.environ.get('COC_TEST_URL','http://127.0.0.1:8766')

def api(path):
    return json.load(urllib.request.urlopen(BASE+'/api/'+path,timeout=30))

async def run():
    report={'url':BASE,'passed':False,'errors':[]}
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True)
        page=await browser.new_page(viewport={'width':1600,'height':1100})
        page.on('pageerror',lambda e:report['errors'].append(str(e)))
        cdp=await page.context.new_cdp_session(page)
        await cdp.send('Network.enable')
        await cdp.send('Network.emulateNetworkConditions',{'offline':False,'latency':80,'downloadThroughput':625000,'uploadThroughput':250000})
        try:
            await page.goto(BASE)
            await page.wait_for_function('frameMeta!==null && state?.original_controls && !cameraBusy',timeout=30000)
            assert await page.locator('#nativeControls').is_visible()
            assert not await page.locator('#legacyArmy').is_visible()
            async def point(x,y):
                return await page.evaluate('([x,y])=>{const r=renderRect();return [r.left+x*r.width/1280,r.top+y*r.height/720]}',[x,y])
            async def click_card(data):
                card=next(c for c in api('original-controls')['cards'] if c['data']==data)
                x1,y1,x2,y2=card['bounds']
                x,y=await point((x1+x2)/2,(y1+y2)/2)
                await page.mouse.click(x,y)
                await page.evaluate('nativeInputChain')
            before=api('state')
            await click_card(4000013)
            assert api('state')['frame']==before['frame']
            report['selection_keeps_logic_paused']=True
            # A drag on the fixed overview cancels native world input.
            x,y=await point(600,350)
            await page.mouse.move(x,y);await page.mouse.down()
            await page.wait_for_timeout(200)
            await page.mouse.move(x+90,y+25,steps=15)
            await page.mouse.up();await page.evaluate('nativeInputChain')
            assert not api('state')['commands']
            assert api('state')['frame']==before['frame']
            report['overview_drag_cancels_deployment']=True
            # Native army bar handles horizontal dragging, without battle ticks.
            cards_before=api('original-controls')['cards']
            x,y=await point(1050,650);tx,ty=await point(400,650)
            await page.mouse.move(x,y);await page.mouse.down()
            await page.wait_for_timeout(200)
            await page.mouse.move(tx,ty,steps=30)
            await page.mouse.up();await page.evaluate('nativeInputChain')
            cards_after=api('original-controls')['cards']
            shift=max(abs(a['bounds'][0]-b['bounds'][0]) for a,b in zip(cards_before,cards_after))
            assert shift>30,shift
            assert not api('state')['commands']
            report['native_army_scroll_pixels']=shift
            # Restore cards and deploy using the actual original Golem card.
            await page.mouse.move(tx,ty);await page.mouse.down()
            await page.wait_for_timeout(200)
            await page.mouse.move(x,y,steps=30)
            await page.mouse.up();await page.evaluate('nativeInputChain')
            await click_card(4000013)
            await page.evaluate('manuallyPaused=true')
            proj=api('projection')['points']
            # Use the server's actual projection, via the same affine inverse.
            p0,q,r=proj
            a,b=(q['x']-p0['x'])/1280,(q['y']-p0['y'])/1280
            c,d=(r['x']-p0['x'])/720,(r['y']-p0['y'])/720
            dx,dy=1-p0['x'],24-p0['y'];det=a*d-b*c
            x,y=await point((d*dx-c*dy)/det,(a*dy-b*dx)/det)
            await page.mouse.click(x,y);await page.evaluate('nativeInputChain')
            state=api('state');assert state['commands'][-1]['data']==4000013 and state['commands'][-1]['result']==0
            report['native_deployment']=state['commands'][-1]
            await page.click('#zoomin')
            await page.wait_for_function('nativeCommit===null&&!cameraBusy&&identity(localView)',timeout=30000)
            revision=api('state')['camera_revision']
            x,y=await point(640,330)
            await page.mouse.move(x,y);await page.mouse.down()
            await page.mouse.move(x+80,y+20,steps=20);await page.mouse.up()
            await page.wait_for_function('nativeCommit===null&&!cameraBusy&&identity(localView)',timeout=30000)
            assert api('state')['camera_revision']>revision
            assert len(api('state')['commands'])==1
            report['detail_pan_without_deployment']=True
            await page.click('#fit')
            await page.wait_for_function('nativeCommit===null&&!cameraBusy&&identity(localView)',timeout=30000)
            await click_card(4000001)
            proj=api('projection')['points'];p0,q,r=proj
            a,b=(q['x']-p0['x'])/1280,(q['y']-p0['y'])/1280
            c,d=(r['x']-p0['x'])/720,(r['y']-p0['y'])/720
            dx,dy=1-p0['x'],24-p0['y'];det=a*d-b*c
            x,y=await point((d*dx-c*dy)/det,(a*dy-b*dx)/det)
            await page.evaluate('manuallyPaused=false')
            await page.mouse.move(x,y);await page.mouse.down()
            await page.wait_for_timeout(850)
            await page.mouse.up();await page.evaluate('nativeInputChain')
            await page.wait_for_timeout(250)
            released=api('state')
            archers=[c for c in released['commands'] if c.get('data')==4000001 and c['result']==0]
            assert len(archers)>=2
            await page.wait_for_timeout(400)
            assert len(api('state')['commands'])==len(released['commands'])
            report['original_long_press_deployments']=len(archers)
            report['release_stops_repeated_deployment']=True
            await page.evaluate('startPlayback(false,false)')
            await page.wait_for_function('!playing&&!playPending')
            await page.screenshot(path=str(ROOT/'android-runtime/original-controls-browser.png'),full_page=True)
            assert not report['errors']
            report['passed']=True
        except Exception as exc:
            report['failure']=repr(exc)
            report['status']=await page.locator('#status').inner_text()
            await page.screenshot(path=str(ROOT/'android-runtime/original-controls-browser-failure.png'),full_page=True)
        finally:
            await browser.close()
    (ROOT/'android-runtime/original-controls-browser.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    assert report['passed'],report

if __name__=='__main__':asyncio.run(run())
