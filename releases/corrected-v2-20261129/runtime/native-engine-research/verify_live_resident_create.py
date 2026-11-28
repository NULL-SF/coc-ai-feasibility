"""Actual browser creation, frame delivery and episode cursors on resident 8766."""
import asyncio
import hashlib
import json
import time
import urllib.error
from playwright.async_api import async_playwright
from verify_remote_frontend import api,settled
from engine_runtime import ROOT

async def main():
    initial=await asyncio.to_thread(api,'state');pid=initial['pid'];reports=[]
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True);page=await browser.new_page(viewport={'width':1600,'height':1100})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        cdp=await page.context.new_cdp_session(page);await cdp.send('Network.enable')
        await cdp.send('Network.emulateNetworkConditions',{'offline':False,'latency':80,'downloadThroughput':625000,'uploadThroughput':250000})
        await page.goto('http://127.0.0.1:8766/');await page.wait_for_function('frameMeta!==null && !cameraBusy')
        for _ in range(3):
            # Increase the preceding episode's revision before resetting it.
            await page.keyboard.press('Control+Equal');await settled(page)
            old=await asyncio.to_thread(api,'state');start=time.perf_counter()
            await page.click('#create')
            await page.wait_for_function('(old)=>!creating && frameMeta!==null && !cameraBusy && frameMeta.battle_id===state.battle_id && state.battle_id!==old',arg=old['battle_id'],timeout=20000)
            click_seconds=time.perf_counter()-start
            state=await asyncio.to_thread(api,'state')
            assert state['pid']==pid and state['creation']['mode']=='resident'
            assert state['frame']['step']==state['image_step']==0 and state['frame']['native_checksum']==57790432
            assert not state['commands'] and not state['error'] and await page.evaluate('overviewMode')
            try:await asyncio.to_thread(api,'observations?after=-1&battle_id='+old['battle_id'])
            except urllib.error.HTTPError as e:assert e.code==400
            else:raise AssertionError('Old episode cursor accepted')
            report={'pid':pid,'native_create_seconds':state['creation']['elapsed_seconds'],
                    'click_to_new_episode_image_seconds':click_seconds,'new_episode_initial_state_correct':True,'old_cursor_rejected':True}
            reports.append(report);print('BROWSER_CREATE',json.dumps(report),flush=True)
        assert not errors,errors
        await page.screenshot(path=str(ROOT/'android-runtime/resident-battle-ready.png'),full_page=True)
        report={'passed':True,'network':{'download_mbps':5,'latency_ms':80},'cycles':reports,'same_process':True,'browser_errors':errors,
            'frontend_sha256':{name:hashlib.sha256((ROOT/'visualization'/name).read_bytes()).hexdigest() for name in ['original.js','original.html','original.css']}}
        (ROOT/'android-runtime/resident-live-create-verification.json').write_text(json.dumps(report,indent=2)+'\n')
        await browser.close()

if __name__=='__main__':asyncio.run(main())
