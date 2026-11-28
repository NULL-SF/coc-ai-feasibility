"""Verify the actual frontend at 5 Mbps/80 ms and retain every AI tick.

The browser is throttled; the local AI consumer is not. This models VSCode SSH
viewing while AI/training runs beside the simulator, rather than localhost-only
MJPEG measurements. The fixed original slow-reader trace is the physics oracle.
"""
import asyncio
import gzip
import hashlib
import json
import statistics
import threading
import time
import urllib.request
from pathlib import Path
from playwright.async_api import async_playwright
from engine_runtime import ROOT, OUT
from original_battle_client import OriginalBattleClient


def api(path,value=None):
    request=urllib.request.Request('http://127.0.0.1:8766/api/'+path,
        data=None if value is None else json.dumps(value).encode(),headers={'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(request,timeout=180))


async def settled(page):
    await page.wait_for_function('nativeCommit===null && !cameraBusy && !cameraPending && pointers.size===0 && Math.abs(localView.scale-1)<.0001 && Math.abs(localView.dx)<.1 && Math.abs(localView.dy)<.1',timeout=30000)


async def main():
    for _ in range(120):
        try:
            state=api('state');break
        except Exception:await asyncio.sleep(1)
    if state['scenario_id']!='th11-comprehensive' or state['frame']['step']!=0:
        await asyncio.to_thread(api,'create',{'scenario':json.loads((OUT/'th11-comprehensive.json').read_text())})
    expected=await asyncio.to_thread(lambda:json.load(gzip.open(ROOT/'android-runtime/th11-loaded-headless-full.json.gz','rt'))['frames'])
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True)
        page=await browser.new_page(viewport={'width':1600,'height':1100},has_touch=True)
        errors=[];camera_requests=[];camera_responses=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:camera_requests.append(r.post_data_json) if r.url.endswith('/api/camera') else None)
        async def response(r):
            if r.url.endswith('/api/camera') and r.ok:camera_responses.append(await r.json())
        page.on('response',response)
        cdp=await page.context.new_cdp_session(page)
        await cdp.send('Network.enable')
        await cdp.send('Network.emulateNetworkConditions',{'offline':False,'latency':80,
            'downloadThroughput':625000,'uploadThroughput':250000})
        await page.goto('http://127.0.0.1:8766/')
        await page.wait_for_function('frameMeta!==null && transportMode==="vp8"',timeout=30000)
        assert api('state')['frame']==expected[0]
        box=await page.locator('#viewport').bounding_box()
        px,py=box['x']+box['width']*.60,box['y']+box['height']*.52
        await page.mouse.move(px,py)
        await page.evaluate('window.previewStart=performance.now()')
        await page.click('#zoomin')
        await page.wait_for_function('lastPreviewAt>previewStart && localView.scale>1')
        preview_ms=await page.evaluate('lastPreviewAt-previewStart')
        await settled(page)
        assert camera_responses
        zoom_response=camera_responses[-1]
        transform=zoom_response['applied_transform']
        # Get the same untransformed viewport coordinate used by the handler.
        anchor={'x':640,'y':360}
        anchor_error=max(abs(transform['scale']*anchor['x']+transform['dx']-anchor['x']),
                         abs(transform['scale']*anchor['y']+transform['dy']-anchor['y']))
        assert anchor_error<1,anchor_error
        start=len(camera_requests)
        await page.mouse.move(px,py);await page.mouse.down()
        await page.mouse.move(px+120,py+35,steps=36)
        await page.mouse.up();await settled(page)
        drag_requests=len(camera_requests)-start
        assert drag_requests==1,drag_requests
        assert api('state')['frame']==expected[0]
        assert not api('state')['commands']
        await page.click('#fit');await settled(page)
        # Touch pinch is a gesture, never two deployments.
        box=await page.locator('#viewport').bounding_box();cx=box['x']+box['width']/2;cy=box['y']+box['height']/2
        await cdp.send('Input.dispatchTouchEvent',{'type':'touchStart','touchPoints':[{'x':cx-60,'y':cy,'id':1},{'x':cx+60,'y':cy,'id':2}]})
        await cdp.send('Input.dispatchTouchEvent',{'type':'touchMove','touchPoints':[{'x':cx-90,'y':cy,'id':1},{'x':cx+90,'y':cy,'id':2}]})
        await cdp.send('Input.dispatchTouchEvent',{'type':'touchEnd','touchPoints':[]})
        await settled(page)
        assert not api('state')['commands']
        await page.click('#fit');await settled(page)
        await page.click('#fullscreen');await page.wait_for_function('document.fullscreenElement!==null')
        ratio=await page.evaluate('renderRect().width/renderRect().height')
        assert abs(ratio-16/9)<.001
        await page.evaluate('document.exitFullscreen()');await page.wait_for_function('document.fullscreenElement===null')
        await page.wait_for_timeout(200)
        assert api('state')['frame']==expected[0]
        client=OriginalBattleClient();consumed=[];ai_errors=[];pulls=[]
        def consume():
            stalled=False
            try:
                while client.after<len(expected)-1:
                    started=time.perf_counter();frames=client.pull(limit=73)
                    if frames:
                        assert frames==expected[len(consumed):len(consumed)+len(frames)]
                        consumed.extend(frames);pulls.append((time.perf_counter()-started)*1000)
                    if client.after>500 and not stalled:stalled=True;time.sleep(3)
                    else:time.sleep(.08)
            except Exception as e:ai_errors.append(repr(e))
        thread=threading.Thread(target=consume,daemon=True);thread.start()
        await page.evaluate('''window.networkFrameTimes=[];window.networkHashes=[];const c=document.createElement('canvas');c.width=160;c.height=90;const ctx=c.getContext('2d',{willReadFrequently:true});let last=null;
function sample(){if(playing&&frameMeta){ctx.drawImage(document.querySelector('#frame'),0,0,160,90);const d=ctx.getImageData(0,0,160,90).data;let h=2166136261;for(let i=0;i<d.length;i++)h=Math.imul(h^d[i],16777619);if(h!==last){networkFrameTimes.push(performance.now());networkHashes.push(h);last=h}}requestAnimationFrame(sample)}sample();window.beginReceived=receivedBytes;''')
        await page.evaluate('startPlayback(true,true)')
        began=time.monotonic()
        while True:
            await page.wait_for_timeout(5000)
            state=await page.evaluate('state')
            print('Remote:',state['frame']['step'],'mode',await page.evaluate('transportMode'),'AI',client.after,flush=True)
            assert not errors and not state['error'] and not ai_errors,(errors,state.get('error'),ai_errors)
            if state['frame']['ended']:break
            assert time.monotonic()-began<240
        times=await page.evaluate('networkFrameTimes');intervals=[b-a for a,b in zip(times,times[1:])]
        data_bytes=await page.evaluate('receivedBytes-beginReceived')
        elapsed=(times[-1]-times[0])/1000
        await asyncio.to_thread(thread.join,30)
        assert not thread.is_alive() and not ai_errors and consumed==expected
        actual=await asyncio.to_thread(api,'export')
        assert actual['frames']==expected
        assert len(actual['commands'])==57 and all(x['result']==0 for x in actual['commands'])
        await page.screenshot(path=str(ROOT/'android-runtime/remote-video-complete.png'),full_page=True)
        # Exercise JPEG fallback after the same battle; it has a separate framed
        # decoder and exposes matching camera metadata, not the old MJPEG path.
        await page.evaluate('void startStream(true)')
        await page.wait_for_function('transportMode==="jpeg"',timeout=15000)
        before=await page.evaluate('presented');await page.click('#zoomin');await settled(page)
        assert await page.evaluate('presented')>before
        report={'passed':True,'network':{'download_mbps':5,'upload_mbps':2,'latency_ms':80},
            'transport':'vp8 WebCodecs','all_complete_frames_equal':len(expected),'ai_complete_frames_equal':len(consumed),
            'ai_stall_seconds':3,'accepted_commands':57,'browser_errors':errors,
            'display_fps':(len(times)-1)/elapsed,'median_frame_ms':statistics.median(intervals),
            'p95_frame_ms':sorted(intervals)[int(len(intervals)*.95)],'max_frame_ms':max(intervals),
            'received_mbps':data_bytes*8/elapsed/1e6,'local_button_zoom_preview_ms':preview_ms,
            'button_anchor_error_pixels':anchor_error,'drag_native_requests_for_36_moves':drag_requests,
            'drag_pinch_no_deploy':True,'fullscreen_aspect_ratio_preserved':True,'jpeg_fallback_passed':True,
            'ai_pull_median_ms':statistics.median(pulls),'video_metrics':state['video_transport'],
            'source_sha256':{name:hashlib.sha256((ROOT/'native-engine-research'/name).read_bytes()).hexdigest() for name in ['serve_original_battle.py','live_video_transport.py','render_original_scene.py','pipelined_original_readback.py','native_jpeg_transport.c']},
            'frontend_sha256':{name:hashlib.sha256((ROOT/'visualization'/name).read_bytes()).hexdigest() for name in ['original.html','original.js','original.css']},
            'official_client_reference':False}
        (ROOT/'android-runtime/remote-frontend-verification.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
        await browser.close()


if __name__=='__main__':asyncio.run(main())
