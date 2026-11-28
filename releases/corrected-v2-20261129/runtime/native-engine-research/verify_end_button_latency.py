"""Measure End Battle UI in a private engine/HTTP server, without live resets."""
import asyncio
import json
import os
import signal
import threading
import time
from functools import partial

from playwright.async_api import async_playwright
from engine_runtime import ROOT, OUT
from probe_first_battle import SCENARIO
import serve_original_battle as service


async def run():
    target = ROOT/'android-runtime/end-button-audit'
    target.mkdir(exist_ok=True)
    label = os.environ.get('LABEL', 'before')
    b = service.battle
    source = json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0]
    source['layout'] = SCENARIO
    b.create(source)
    b.advance({'steps':120, 'actions':[dict(a,offset=a['step']) for a in source['actions'] if a['step']<120]})
    server = service.ThreadingHTTPServer(('127.0.0.1', 0), partial(service.Handler, directory=str(ROOT/'visualization')))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = 'http://127.0.0.1:'+str(server.server_port)
    checks = []
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(args=['--no-sandbox'])
            page = await browser.new_page(viewport={'width':1600, 'height':1100})
            errors = []
            page.on('pageerror', lambda e: errors.append(str(e)))
            cdp = await page.context.new_cdp_session(page)
            await cdp.send('Network.enable')
            await cdp.send('Network.emulateNetworkConditions', {'offline':False, 'latency':80,
                           'downloadThroughput':625000, 'uploadThroughput':250000})
            for playing in (False, True):
                if playing:
                    await asyncio.to_thread(b.create, source)
                    await asyncio.to_thread(b.advance, {'steps':120, 'actions':[dict(a,offset=a['step']) for a in source['actions'] if a['step']<120]})
                    await asyncio.to_thread(b.set_playing, {'playing':True})
                await page.goto(base)
                await page.wait_for_function('frameMeta && !cameraBusy && !creating && chosen', timeout=30000)
                await page.evaluate('''() => {
                  window.frameTimes=[];window.touchReports=[];
                  const oldPaint=paint;paint=()=>{const n=presented;oldPaint();if(presented>n)frameTimes.push(performance.now());};
                  const original=window.fetch;window.fetch=async (url,options)=>{
                    const started=performance.now(),result=await original(url,options);
                    if(url==='/api/touch'){const data=await result.clone().json();touchReports.push({roundTrip:performance.now()-started,...data.input_packet});}
                    return result;
                  };
                }''')
                async def click(x, y):
                    point = await page.evaluate('([x,y])=>{const r=renderRect();return [r.left+x*r.width/1280,r.top+y*r.height/720]}', [x,y])
                    await page.mouse.click(*point)
                    await page.evaluate('nativeInputChain')
                started = time.perf_counter()
                before_popup = b.observe() if not playing else None
                await click(80, 558)
                acknowledged = time.perf_counter()
                with b.lock:
                    windows = b.stepper.exports_sync.inspect_battle_windows()
                await page.screenshot(path=str(target/f'{label}-opened-{playing}.png'))
                assert any(w['vtable']=='0x180c258' for w in windows), (windows,await page.evaluate('({reports:touchReports,status:document.getElementById("status").textContent})'))
                await page.wait_for_timeout(1000)
                if not playing:
                    assert b.observe() == before_popup, 'UI presentation advanced combat state'
                await page.screenshot(path=str(target/f'{label}-playing-{playing}.png'))
                timings = await page.evaluate('({frames:frameTimes,touches:touchReports})')
                dt = sorted(y-x for x,y in zip(timings['frames'],timings['frames'][1:]))
                checks.append({'playing':playing, 'click_ack_ms':round((acknowledged-started)*1000,2),
                               'p95_display_interval_ms':dt[int(len(dt)*.95)] if dt else None,
                               'display_fps':(len(timings['frames'])-1)*1000/(timings['frames'][-1]-timings['frames'][0]),
                               'display_frames':len(timings['frames']), 'touches':timings['touches']})
                await click(760,450)
                deadline = time.monotonic()+12
                while not b.frames[-1]['ended']:
                    assert time.monotonic()<deadline, 'End command not executed'
                    await asyncio.sleep(.02)
                assert b.commands[-1]['command_type']==7075
                step = b.env.step_index
                await page.wait_for_timeout(700)
                assert b.env.step_index == step
                print('MEASURE', json.dumps(checks[-1]), flush=True)
            await browser.close()
            assert not errors, errors
        from verify_original_end_confirmation import run as verify_confirmation
        await asyncio.to_thread(verify_confirmation, b)
        report = {'passed':True, 'network_latency_ms':80, 'checks':checks, 'browser_errors':errors}
        (target/f'{label}.json').write_text(json.dumps(report, indent=2)+'\n')
    finally:
        server.shutdown()
        b.stop()


if __name__=='__main__':
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
    asyncio.run(run())
