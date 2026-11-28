"""Measure real browser rapid clicks over an 80 ms/5 Mbps network model."""
import asyncio
import json
import os
import time
import urllib.request
from playwright.async_api import async_playwright
from engine_runtime import ROOT,OUT
from serve_original_battle import Battle

BASE=os.environ.get('COC_TEST_URL','http://127.0.0.1:8766')
LABEL=os.environ.get('LABEL','after')

def api(path,value=None):
    req=urllib.request.Request(BASE+'/api/'+path,data=None if value is None else json.dumps(value).encode(),headers={'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(req,timeout=60))

async def main():
    await asyncio.to_thread(api,'create',{'scenario':json.loads((OUT/'th11-original-controls.json').read_text())})
    report={'passed':False,'url':BASE,'network':{'download_mbps':5,'latency_ms':80},'browser_errors':[]}
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True)
        page=await browser.new_page(viewport={'width':1600,'height':1100})
        page.on('pageerror',lambda e:report['browser_errors'].append(str(e)))
        requests=[]
        page.on('request',lambda r:requests.append(r.post_data_json) if r.url.endswith('/api/touch') else None)
        cdp=await page.context.new_cdp_session(page)
        await cdp.send('Network.enable')
        await cdp.send('Network.emulateNetworkConditions',{'offline':False,'latency':80,'downloadThroughput':625000,'uploadThroughput':250000})
        await page.goto(BASE)
        await page.wait_for_function('frameMeta!==null&&!cameraBusy&&nativeCommit===null')
        await page.evaluate('manuallyPaused=true')
        async def screen(x,y):
            return await page.evaluate('([x,y])=>{const r=renderRect();return [r.left+x*r.width/1280,r.top+y*r.height/720]}',[x,y])
        c=next(c for c in api('original-controls')['cards'] if c['data']==4000006)
        x1,y1,x2,y2=c['bounds'];await page.mouse.click(*await screen((x1+x2)/2,(y1+y2)/2))
        await page.evaluate('nativeInputChain')
        point=Battle.world_to_screen(api('projection')['points'],{'x':1,'y':24})
        xy=await screen(point['x'],point['y']);start=time.perf_counter();before=len(requests)
        for _ in range(8):await page.mouse.click(*xy)
        clicks_finished=time.perf_counter()
        await page.evaluate('nativeInputChain')
        await page.wait_for_function('state.commands.length===8',timeout=15000)
        acknowledged=time.perf_counter()
        state=api('state');frames=api('observations?after=-1&limit=240')['frames']
        assert len(frames)==state['frame']['step']+1==9
        assert len(state['commands'])==8 and all(c['data']==4000006 and c['result']==0 for c in state['commands'])
        assert not report['browser_errors']
        report.update(passed=True,clicks=8,click_generation_ms=round((clicks_finished-start)*1000,1),
                      all_commands_confirmed_ms=round((acknowledged-start)*1000,1),
                      tail_after_last_click_ms=round((acknowledged-clicks_finished)*1000,1),
                      input_http_requests=len(requests)-before,packet_event_counts=[len(v.get('events',[])) for v in requests[before:]],
                      all_ticks_retained=True,commands=state['commands'])
        await browser.close()
    (ROOT/'android-runtime'/f'native-input-burst-{LABEL}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':asyncio.run(main())
