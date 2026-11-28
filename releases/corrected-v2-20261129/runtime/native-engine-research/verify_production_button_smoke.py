"""Non-destructive production smoke; skip editor takeover if the user is editing."""
import asyncio
import gzip
import json
import time
from pathlib import Path
from playwright.async_api import async_playwright
from engine_runtime import ROOT

OUT=ROOT/'android-runtime/full-button-audit'
BASE='http://127.0.0.1:8766'


async def main():
    async with async_playwright() as pw:
        browser=await pw.chromium.launch(args=['--no-sandbox'])
        context=await browser.new_context(viewport={'width':1600,'height':1200})
        page=await context.new_page();errors=[];checks=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        async def api(path):
            r=await context.request.get(BASE+'/api/'+path,timeout=30000)
            value=await r.json();assert r.ok,value;return value
        saved=await api('configuration/saved')
        with gzip.open(OUT/'live-backup/before-restart-configuration-saved.json.gz','rt') as f:
            assert saved==json.load(f),'Saved configuration changed during reload'
        await page.goto(BASE+'/');await page.wait_for_function('chosen && frameMeta && !cameraBusy && !nativeCommit',timeout=90000)
        before=await api('view-state');assert not before['error'] and before['frame']['step']==0
        assert await page.locator('#nextConfiguration').is_hidden()
        card=next(c for c in (await api('original-controls'))['cards'] if c['data']==4000000)
        x1,y1,x2,y2=card['bounds']
        xy=await page.evaluate('([x,y])=>{const r=renderRect();return [r.left+x*r.width/1280,r.top+y*r.height/720]}',[(x1+x2)/2,(y1+y2)/2])
        await page.mouse.click(*xy);await page.evaluate('nativeInputChain')
        assert not (await page.locator('#status').inner_text()).startswith('Error:')
        checks.extend(['saved configuration survived reload unchanged','production GPU frame visible','native first card selection succeeds'])
        await page.goto(BASE+'/configuration.html');await page.wait_for_function('report && !pending')
        for summary in ['.advanced summary','.diagnostics summary']:
            await page.locator(summary).click();await page.locator(summary).click()
        army=page.locator('input[aria-label="army Barbarian"]');old=await army.input_value()
        for value in ['','-1','0.5','10000']:
            await army.fill(value);assert await page.locator('#saveConfiguration').is_disabled()
        await army.fill(old);await page.click('#discardComposition');await page.wait_for_function('!pending && !draftDirty()')
        await page.click('#tab-defense');await page.locator('.building-tools').first.locator('summary').click()
        ident=await page.evaluate('report.objects.find(o=>o.aim_step).id')
        await page.select_option('#object',str(ident));await page.fill('#aim','-1')
        assert await page.locator('#saveConfiguration').is_disabled()
        # Invalid direction never enters the scenario and therefore needs no
        # Undo button; reload discards the invalid input field itself.
        await page.click('#reload');await page.wait_for_function('!pending && !draftDirty()')
        checks.append('disclosures and invalid quantity/direction controls checked')
        active=await api('editor/state')
        if active['editing']:
            checks.append('active user editor preserved; production editor takeover skipped')
        else:
            start=time.monotonic();await page.click('#openEditor');await page.wait_for_timeout(3500)
            progress=await page.locator('#status').inner_text();assert '已等待' in progress,progress
            await page.wait_for_url('**/editor.html?session=*',timeout=180000)
            await page.wait_for_function('state?.ready && frameMeta && inputToken && !syncing',timeout=60000)
            elapsed=round(time.monotonic()-start,2)
            await page.screenshot(path=str(OUT/'production-editor.png'),full_page=True)
            async def click(x,y):
                await page.locator('#view').scroll_into_view_if_needed();r=await page.locator('#view').bounding_box()
                await page.mouse.click(r['x']+x*r['width']/1280,r['y']+y*r['height']/720)
                await page.wait_for_function('!sending && !queue.length');await page.wait_for_timeout(500)
            await click(1170,451)
            if (await api('editor/state'))['editing']:await click(760,450)
            await page.wait_for_function('!state.editing && !syncing',timeout=30000)
            assert not await page.locator('#error').inner_text(),await page.locator('#error').inner_text()
            assert await api('configuration/saved')==saved
            after=await api('view-state');assert after['battle_id']==before['battle_id'] and after['frame']==before['frame']
            await click(1230,48);await page.wait_for_url('**/original.html',timeout=30000)
            checks.append({'production_editor_open_cancel_close':True,'cold_seconds':elapsed,
                           'progress':progress,'saved_revision':saved['revision'],'battle_retained':True})
        assert not errors,errors
        result={'passed':True,'checks':checks,'browser_errors':errors,'battle_id':before['battle_id']}
        (OUT/'production.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps(result,ensure_ascii=False),flush=True)
        await browser.close()


if __name__=='__main__':asyncio.run(main())
