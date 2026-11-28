"""Browser regressions for interrupted startup/create and streaming recovery.

Uses the running local service. Only lost_create_response changes its scene,
and restores the exact saved scenario afterward. Faults are injected in-browser.
"""
import asyncio
import json
from pathlib import Path

from playwright.async_api import async_playwright

BASE = 'http://127.0.0.1:8766'
OUT = Path(__file__).resolve().parents[1] / 'android-runtime/timeout-audit'


async def ready(page):
    await page.wait_for_function('chosen && frameMeta && !cameraBusy && !creating', timeout=30000)


async def run():
    OUT.mkdir(exist_ok=True)
    checks = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=['--no-sandbox'])
        for case in ('startup_interruption', 'create_timeout', 'lost_create_response',
                     'serialized_progress', 'background_stream', 'stalled_video',
                     'api_timeout_details', 'editor_background_stream'):
            page = await browser.new_page(viewport={'width':1600, 'height':1050})
            errors = []
            page.on('pageerror', lambda e: errors.append(str(e)))
            source = None
            try:
                if case == 'startup_interruption':
                    progress_calls = 0
                    view_calls = 0
                    posts = []
                    page.on('request', lambda r: posts.append(r.url) if r.method == 'POST' and '/create' in r.url else None)
                    async def progress(route):
                        nonlocal progress_calls
                        progress_calls += 1
                        if progress_calls == 1:
                            await route.fulfill(json={'active':True, 'elapsed':1, 'stage':'loading'})
                        elif progress_calls == 2:
                            await route.abort('timedout')
                        else:
                            await route.continue_()
                    async def view(route):
                        nonlocal view_calls
                        view_calls += 1
                        if view_calls == 1:
                            await route.fulfill(json={'frame':None, 'error':None})
                        else:
                            await route.continue_()
                    await page.route('**/api/progress', progress)
                    await page.route('**/api/view-state', view)
                    await page.goto(BASE)
                    await page.wait_for_function('document.getElementById("status").textContent.includes("自动重新连接")')
                    assert await page.locator('#loading').is_hidden()
                    await ready(page)
                    assert not posts, posts
                else:
                    await page.goto(BASE)
                    await ready(page)
                    if case == 'create_timeout':
                        await page.evaluate('''() => {
                          const original=window.fetch;
                          window.createAttempts=0;
                          window.fetch=(url,options)=>{
                            if(url==='/api/create'){
                              window.createAttempts++;
                              return Promise.reject(new DOMException('signal timed out','TimeoutError'));
                            }
                            return original(url,options);
                          };
                        }''')
                        async def slow_recovery(route):
                            await asyncio.sleep(.8)
                            await route.continue_()
                        await page.route('**/api/view-state', slow_recovery)
                        await page.click('#create')
                        await page.wait_for_function('document.getElementById("status").textContent.includes("POST /api/create")')
                        assert await page.locator('#loading').is_hidden()
                        await page.wait_for_function('!creating && !busy')
                        await page.wait_for_function('frameMeta && performance.now()-window.lastFrameAt<1500')
                        assert await page.evaluate('window.createAttempts') == 1
                    elif case == 'lost_create_response':
                        response = await page.request.get(BASE+'/api/scenario')
                        source = (await response.json())['scenario']
                        calls = 0
                        async def lost_response(route):
                            nonlocal calls
                            calls += 1
                            response = await route.fetch(timeout=150000)
                            assert response.ok, await response.text()
                            await route.abort('failed')
                        await page.route('**/api/create', lost_response)
                        await page.select_option('#attackTownhall', '18')
                        await page.select_option('#townhall', '6')
                        await page.click('#create')
                        await page.wait_for_function('!creating && !busy', timeout=150000)
                        await ready(page)
                        assert await page.evaluate('state.attacker_townhall===18 && state.townhall===6 && !state.error')
                        assert calls == 1, calls
                        assert await page.locator('#loading').is_hidden()
                        await page.screenshot(path=str(OUT/'recovered-create.png'))
                    elif case == 'serialized_progress':
                        concurrent = maximum = calls = 0
                        async def slow_progress(route):
                            nonlocal concurrent, maximum, calls
                            calls += 1
                            concurrent += 1
                            maximum = max(maximum, concurrent)
                            try:
                                await asyncio.sleep(1.6)
                                await route.fulfill(json={'active':True, 'elapsed':2, 'stage':'audit'})
                            finally:
                                concurrent -= 1
                        async def rejected_create(route):
                            await asyncio.sleep(4.2)
                            await route.fulfill(status=400, json={'error':'audit delayed rejection'})
                        await page.route('**/api/progress', slow_progress)
                        await page.route('**/api/create', rejected_create)
                        await page.click('#create')
                        await page.wait_for_function('!creating && !busy', timeout=15000)
                        assert maximum == 1 and calls >= 2, (maximum, calls)
                        assert await page.locator('#loading').is_hidden()
                    elif case in ('background_stream', 'editor_background_stream'):
                        if case == 'editor_background_stream':
                            await page.goto(BASE+'/editor.html')
                            await page.wait_for_function('frameMeta && streamAbort', timeout=30000)
                        await page.evaluate('''() => {
                          Object.defineProperty(document,'hidden',{configurable:true,get:()=>true});
                          document.dispatchEvent(new Event('visibilitychange'));
                        }''')
                        assert await page.evaluate('streamAbort===null && decoder===null')
                        await page.evaluate('''() => {
                          Object.defineProperty(document,'hidden',{configurable:true,get:()=>false});
                          document.dispatchEvent(new Event('visibilitychange'));
                        }''')
                        await page.wait_for_function('frameMeta && streamAbort && !streamAbort.signal.aborted', timeout=10000)
                    elif case == 'stalled_video':
                        # Keep a fetch pending until aborted, as a stalled tunnel does.
                        await page.evaluate('''() => {
                          const original=window.fetch;window.stalls=0;
                          window.fetch=(url,options)=>{
                            if(url==='/api/video' && window.stalls++===0)
                              return new Promise((resolve,reject)=>options.signal.addEventListener('abort',()=>reject(options.signal.reason),{once:true}));
                            return original(url,options);
                          };
                          void startStream();
                        }''')
                        await page.wait_for_function('transportMode==="jpeg" && performance.now()-window.lastFrameAt<1500', timeout=15000)
                    elif case == 'api_timeout_details':
                        result = await page.evaluate('''async () => {
                          const originalFetch=window.fetch, originalTimeout=AbortSignal.timeout;
                          let calls=0;
                          window.fetch=(url,options)=>{calls++;return new Promise((resolve,reject)=>options.signal.addEventListener('abort',()=>reject(options.signal.reason),{once:true}));};
                          AbortSignal.timeout=()=>originalTimeout.call(AbortSignal,50);
                          try{await requestAPI('create',{});}catch(e){return {calls,code:e.code,path:e.requestPath,message:e.message};}
                          finally{window.fetch=originalFetch;AbortSignal.timeout=originalTimeout;}
                        }''')
                        assert result['calls'] == 1 and result['code'] == 'request_timeout', result
                        assert 'POST /api/create' in result['message'] and '150 秒' in result['message'], result
                assert not errors, errors
                checks.append({'case':case, 'passed':True})
                print(case, 'passed', flush=True)
            except Exception as exc:
                checks.append({'case':case, 'passed':False, 'error':str(exc), 'browser_errors':errors})
                print(case, 'FAILED', str(exc), flush=True)
            finally:
                await page.close()
                if source:
                    response = await browser.new_context()
                    try:
                        restored = await response.request.post(BASE+'/api/create', data={'scenario':source, 'view_only':True}, timeout=150000)
                        assert restored.ok, await restored.text()
                    finally:
                        await response.close()
        await browser.close()
    result = {'passed':all(c['passed'] for c in checks), 'checks':checks,
              'user_browser_or_vscode_tunnel_verified':False}
    (OUT/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    assert result['passed'], result


if __name__ == '__main__':
    asyncio.run(run())
