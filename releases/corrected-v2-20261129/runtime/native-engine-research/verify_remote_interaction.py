"""Actual deployment and local camera preview over a throttled browser link."""
import asyncio
import gzip
import hashlib
import json
import statistics
import time
from playwright.async_api import async_playwright
from verify_remote_frontend import api, settled
from engine_runtime import ROOT, OUT

async def main():
    await asyncio.to_thread(api,'create',{'scenario':json.loads((OUT/'th11-comprehensive.json').read_text())})
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True)
        page=await browser.new_page(viewport={'width':1600,'height':1100})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        cdp=await page.context.new_cdp_session(page)
        await cdp.send('Network.enable')
        await cdp.send('Network.emulateNetworkConditions',{'offline':False,'latency':80,'downloadThroughput':625000,'uploadThroughput':250000})
        await page.goto('http://127.0.0.1:8766/')
        await page.wait_for_function('frameMeta!==null && transportMode==="vp8"')
        await page.evaluate('manuallyPaused=true')
        await page.locator('#debugControls > summary').click()
        await page.fill('#x','1');await page.fill('#y','9')
        start=time.perf_counter();await page.click('#deploy')
        await page.wait_for_function('!busy && state.commands.length===1 && frameMeta.step===1')
        deploy_ms=(time.perf_counter()-start)*1000
        print('Deployment displayed:',deploy_ms,'ms',flush=True)
        assert await page.evaluate('state.commands[0].result===0 && state.frame.step===1')
        await page.evaluate('''window.arrivalTimes=[];window.frameAges=[];window.receivedStart=receivedBytes;const paintOriginal=paint;paint=()=>{const n=presented;paintOriginal();if(presented>n&&playing){arrivalTimes.push(performance.now());frameAges.push(Date.now()-frameMeta.created*1000)}}''')
        await page.evaluate('startPlayback(true,true)')
        await page.wait_for_timeout(5000)
        preview=[]
        box=await page.locator('#viewport').bounding_box()
        x=box['x']+box['width']*.55;y=box['y']+box['height']*.5
        await page.mouse.move(x,y)
        for delta in [-80,80,-80,80]:
            await page.evaluate('window.previewStart=performance.now()')
            await page.click('#zoomin' if delta<0 else '#zoomout')
            await page.wait_for_function('lastPreviewAt>previewStart')
            preview.append(await page.evaluate('lastPreviewAt-previewStart'))
            await settled(page)
        await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+80,y+20,steps=20);await page.mouse.up();await settled(page)
        await page.wait_for_timeout(12000)
        await page.evaluate('startPlayback(false,true)')
        await page.wait_for_function('!playing && !playPending && frameMeta.step===state.frame.step')
        # Switching repeatedly while paused must not strand a pending JPEG decode.
        print('Playback and camera done, checking stream switches',flush=True)
        for _ in range(3):
            await page.evaluate('void startStream(true)')
            await page.wait_for_function('transportMode==="jpeg"')
            await page.evaluate('void startStream(true);void startStream(true)')
            before=await page.evaluate('presented')
            await page.wait_for_function('(n)=>presented>n',arg=before)
            await page.evaluate('void startStream()')
            await page.wait_for_function('transportMode==="vp8" && frameMeta!==null')
        before=await page.evaluate('presented');await page.click('#fit');await settled(page)
        await page.wait_for_function('(n)=>presented>n',arg=before)
        await page.screenshot(path=str(ROOT/'android-runtime/th11-ready-browser.png'),full_page=True)
        actual=await asyncio.to_thread(api,'export')
        reference=await asyncio.to_thread(lambda:json.load(gzip.open(ROOT/'android-runtime/th11-loaded-headless-full.json.gz','rt'))['frames'])
        assert actual['frames']==reference[:len(actual['frames'])]
        assert not errors and not actual.get('error')
        times=await page.evaluate('arrivalTimes');ages=await page.evaluate('frameAges');intervals=[b-a for a,b in zip(times,times[1:])]
        report={'presentation_fps':(len(times)-1)*1000/(times[-1]-times[0]),
            'presentation_p95_frame_ms':sorted(intervals)[int(len(intervals)*.95)],
            'presentation_max_frame_ms':max(intervals),'publication_to_browser_age_median_ms':statistics.median(ages),
            'publication_to_browser_age_p95_ms':sorted(ages)[int(len(ages)*.95)],'passed':True,'network':{'download_mbps':5,'upload_mbps':2,'latency_ms':80},
            'manual_coordinate_deployment_to_native_success_and_display_ms':deploy_ms,
            'local_button_zoom_preview_ms':preview,'camera_while_playing_preserved_trace':True,
            'all_complete_prefix_frames_equal':len(actual['frames']),'paused_step':actual['frames'][-1]['step'],
            'repeated_paused_jpeg_restart_passed':True,'browser_errors':errors,
            'frontend_sha256':hashlib.sha256((ROOT/'visualization/original.js').read_bytes()).hexdigest(),
            'official_client_reference':False}
        (ROOT/'android-runtime/remote-interaction-verification.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
        await browser.close()

if __name__=='__main__':asyncio.run(main())
