"""Native single-click latency in a fixed TH11 scene; 5 Mbps/80 ms browser model."""
import sys,asyncio,json,time,urllib.request,os
from engine_runtime import ROOT,OUT
from playwright.async_api import async_playwright
BASE=os.environ.get('COC_TEST_URL','http://127.0.0.1:8766')
def api(path,value=None):
 req=urllib.request.Request(BASE+'/api/'+path,data=None if value is None else json.dumps(value).encode(),headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req,timeout=60))
async def main():
 await asyncio.to_thread(api,'create',{'scenario':json.loads((OUT/'th11-original-controls.json').read_text())})
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True);page=await browser.new_page(viewport={'width':1600,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  cdp=await page.context.new_cdp_session(page);await cdp.send('Network.enable');await cdp.send('Network.emulateNetworkConditions',{'offline':False,'latency':80,'downloadThroughput':625000,'uploadThroughput':250000})
  requests=[];page.on('request',lambda r:requests.append({'url':r.url.split('/')[-1],'at':time.perf_counter()}) if r.method=='POST' else None)
  await page.goto(BASE);await page.wait_for_function('frameMeta!==null&&!cameraBusy&&nativeCommit===null')
  await page.evaluate("manuallyPaused=true")
  async def click(x,y):
   xy=await page.evaluate('([x,y])=>{const r=renderRect();return [r.left+x*r.width/1280,r.top+y*r.height/720]}',[x,y]);await page.mouse.click(*xy)
  card=next(c for c in api('original-controls')['cards'] if c['data']==4000006);x1,y1,x2,y2=card['bounds']
  start=time.perf_counter();n=len(requests);await click((x1+x2)/2,(y1+y2)/2);await page.evaluate('nativeInputChain');select=(time.perf_counter()-start)*1000;selectreq=len(requests)-n
  results=[]
  for index in range(3):
   before=api('state')['frame']['step'];n=len(requests);p0=__import__('serve_original_battle').Battle.world_to_screen(api('projection')['points'],{'x':1,'y':24});start=time.perf_counter();await click(p0['x'],p0['y'])
   await page.wait_for_function('(n)=>state.commands.length>n',arg=index,timeout=10000)
   ack=(time.perf_counter()-start)*1000
   await page.wait_for_function('(n)=>frameMeta.step>n',arg=before,timeout=10000)
   results.append({'ack_ms':round(ack,1),'display_upper_bound_ms':round((time.perf_counter()-start)*1000,1),'requests':len(requests)-n})
   await page.wait_for_timeout(200)
  await page.evaluate('startPlayback(false,false)');await page.wait_for_function('!playing&&!playPending')
  state=api('state');report={'selection_ms':round(select,1),'selection_requests':selectreq,'deployments':results,'errors':errors,'commands':state['commands'],'timings':state['phase_timings_ms'],'network':{'mbps':5,'latency_ms':80}}
  path=ROOT/'android-runtime'/('native-input-latency-'+os.environ.get('LABEL','before')+'.json');path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));await browser.close()
asyncio.run(main())
