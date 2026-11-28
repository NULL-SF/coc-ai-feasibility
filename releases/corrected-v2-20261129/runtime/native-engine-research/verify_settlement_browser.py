"""Observe production native settlement through its real browser stream."""
import asyncio,gzip,json,time,urllib.request
from playwright.async_api import async_playwright
from engine_runtime import ROOT,OUT

def api(name,value=None):
 data=None if value is None else json.dumps(value).encode()
 request=urllib.request.Request('http://127.0.0.1:8766/api/'+name,data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(request,timeout=180) as response:return json.load(response)

async def main():
 began=time.monotonic()
 while True:
  try:
   state=await asyncio.to_thread(api,'state')
   if state.get('error'):raise RuntimeError(state['error'])
   if state.get('frame') is not None:break
  except (urllib.error.URLError,TimeoutError):pass
  assert time.monotonic()-began<150
  await asyncio.sleep(.5)
 scenario=json.loads((OUT/'th11-comprehensive.json').read_text())
 await asyncio.to_thread(api,'create',{'scenario':scenario})
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True);page=await browser.new_page(viewport={'width':1600,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  await page.goto('http://127.0.0.1:8766/')
  await page.wait_for_function('frameMeta!==null')
  state=await asyncio.to_thread(api,'state')
  while not state['frame']['ended']:
   step=state['frame']['step']
   state=await asyncio.to_thread(api,'advance',{'steps':120,'actions':[dict(a,offset=a['step']-step) for a in scenario['actions'] if step<=a['step']<step+120]})
  await page.wait_for_function('(step)=>state?.frame?.ended && frameMeta.step===step',arg=state['frame']['step'])
  await page.wait_for_timeout(12000)
  await page.screenshot(path=str(ROOT/'android-runtime/settlement-audit/production-browser.png'),full_page=True)
  with urllib.request.urlopen('http://127.0.0.1:8766/api/frame.jpg',timeout=10) as r:(ROOT/'android-runtime/settlement-audit/production-th11.jpg').write_bytes(r.read())
  exported=await asyncio.to_thread(api,'export');ref=json.load(gzip.open(ROOT/'android-runtime/th11-loaded-headless-full.json.gz','rt'))['frames']
  assert exported['frames']==ref
  assert not errors and not exported.get('error')
  report={'passed':True,'step':state['frame']['step'],'damage':state['frame']['destruction'],'complete_reference_frames_equal':len(ref),'browser_errors':errors,'presented_frames':await page.evaluate('presented'),'transport':await page.evaluate('transportMode'),'official_client_reference':False}
  (ROOT/'android-runtime/settlement-audit/browser-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
  await browser.close()
if __name__=='__main__':asyncio.run(main())
