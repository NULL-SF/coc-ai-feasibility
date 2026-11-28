"""Exercise real editor video and silent presentation failures without taking the input lease."""
import asyncio,json,time
from pathlib import Path
from playwright.async_api import async_playwright
OUT=Path(__file__).resolve().parents[1]/'android-runtime/editor-stream-recovery-audit';OUT.mkdir(exist_ok=True)
async def main():
 records=[]
 async with async_playwright() as p:
  b=await p.chromium.launch(args=['--no-sandbox'])
  for mode in ['normal','silent_decoder','silent_connection','decoder_stops_later','connection_stops_later']:
   page=await b.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   # Do not take over the user's input lease while checking presentation.
   await page.route('**/api/editor/input/bind',lambda r:r.fulfill(json={'input_token':'presentation-test-only'}))
   await page.route('**/api/editor/input/reset',lambda r:r.fulfill(json={}))
   if mode=='silent_decoder':
    await page.add_init_script('''const OriginalDecoder=window.VideoDecoder;if(OriginalDecoder)window.VideoDecoder=new Proxy(OriginalDecoder,{construct(Target,args){const options={...args[0],output:frame=>frame.close()};return new Target(options)}});''')
   if mode=='silent_connection':
    await page.add_init_script('''const originalFetch=window.fetch;window.fetch=(url,options)=>String(url)==='/api/editor/video'?new Promise((resolve,reject)=>{options.signal.addEventListener('abort',()=>reject(new DOMException('aborted','AbortError')),{once:true})}):originalFetch(url,options);''')
   if mode=='decoder_stops_later':
    await page.add_init_script('''const OriginalDecoder=window.VideoDecoder;if(OriginalDecoder)window.VideoDecoder=new Proxy(OriginalDecoder,{construct(Target,args){return new Target({...args[0],output:frame=>window.simulateStall?frame.close():args[0].output(frame)})}});''')
   if mode=='connection_stops_later':
    await page.add_init_script('''const originalFetch=window.fetch;window.fetch=async(url,options)=>{const response=await originalFetch(url,options);if(String(url)!=='/api/editor/video')return response;const reader=response.body.getReader();return {ok:response.ok,body:{getReader:()=>({read:()=>window.simulateStall?new Promise((resolve,reject)=>options.signal.addEventListener('abort',()=>reject(new DOMException('aborted','AbortError')),{once:true})):reader.read()})}}};''')
   started=time.monotonic();await page.goto('http://127.0.0.1:8766/editor.html')
   await page.wait_for_function('frameMeta!==null && performance.now()-window.editorLastFrame<1500',timeout=20000)
   if mode.endswith('_later'):
    await page.wait_for_timeout(2500)
    await page.evaluate('window.simulateStall=true')
    await page.wait_for_function('document.getElementById("transport").textContent.includes("JPEG") && frameMeta!==null && performance.now()-window.editorLastFrame<1500',timeout=15000)
   before=await page.evaluate('frameMeta.revision');await page.wait_for_timeout(1500)
   value=await page.evaluate('({revision:frameMeta.revision,transport:document.getElementById("transport").textContent,error:document.getElementById("error").textContent})')
   assert value['revision']>before,value
   if mode!='normal':assert 'JPEG' in value['transport'],value
   assert not errors,errors
   records.append({'mode':mode,'passed':True,'elapsed':round(time.monotonic()-started,2),**value,'browser_errors':errors})
   await page.screenshot(path=str(OUT/(mode+'.png')));await page.close()
  await b.close()
 result={'passed':True,'checks':records};(OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
asyncio.run(main())
