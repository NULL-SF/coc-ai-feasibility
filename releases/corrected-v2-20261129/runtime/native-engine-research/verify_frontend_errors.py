"""Browser error paths must preserve/recover streams and avoid unhandled errors."""
import argparse,asyncio,json
from engine_runtime import ROOT
from playwright.async_api import async_playwright

async def run(base='http://127.0.0.1:8766'):
 checks=[]
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True,args=['--no-sandbox'])
  for kind in ('battle_failed_create','configuration_early_clicks','editor_failed_create','editor_decoder_closed_recovery','video_fallback','offline_recovery','editor_blur_releases_pointer'):
   page=await browser.new_page(viewport={'width':1500,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   try:
    if kind=='battle_failed_create':
     await page.goto(base+'/');await page.wait_for_function('frameMeta!==null && !cameraBusy',timeout=60000)
     before=await page.evaluate('state.battle_id')
     async def rejected(route):await route.fulfill(status=400,content_type='application/json',body='{"error":"audit rejected configuration"}')
     await page.route('**/api/create',rejected);await page.click('#create');await page.wait_for_function('!creating')
     assert 'audit rejected' in await page.locator('#status').inner_text()
     await page.wait_for_function('frameMeta!==null && performance.now()-window.lastFrameAt<1500',timeout=5000)
     assert await page.evaluate('state.battle_id')==before
    elif kind=='configuration_early_clicks':
     async def delayed(route):await asyncio.sleep(1);await route.continue_()
     await page.route('**/api/configuration/saved',delayed);await page.goto(base+'/configuration.html')
     # Genuine clicks while initial data is unavailable must be disabled.
     await page.evaluate("()=>{for(const id of ['saveConfiguration','openEditor','random','download'])document.getElementById(id).click()}")
     await page.wait_for_function('report?.known_bounds_passed===true',timeout=30000)
     for width in (390,768,1500):
      await page.set_viewport_size({'width':width,'height':1100});await page.wait_for_timeout(100)
      assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth+2'),('horizontal overflow',width)
    elif kind=='editor_failed_create':
     await page.goto(base+'/editor.html');await page.wait_for_function('state?.ready && window.editorLastFrame>0',timeout=60000)
     async def rejected(route):await route.fulfill(status=400,content_type='application/json',body='{"error":"audit rejected editor"}')
     await page.route('**/api/editor/create',rejected);await page.click('#create');await page.wait_for_function('!creating')
     assert 'audit rejected' in await page.locator('#error').inner_text()
     await page.wait_for_function('frameMeta!==null && performance.now()-window.editorLastFrame<1500',timeout=5000)
    elif kind=='editor_decoder_closed_recovery':
     await page.goto(base+'/editor.html');await page.wait_for_function('decoder!==null && window.editorLastFrame>0',timeout=30000)
     await page.evaluate('decoder.close();void startStream(true)')
     await page.wait_for_function('frameMeta!==null && performance.now()-window.editorLastFrame<1500 && decoder===null',timeout=5000)
    elif kind=='video_fallback':
     await page.add_init_script('window.VideoDecoder=undefined')
     await page.goto(base+'/');await page.wait_for_function('frameMeta!==null && transportMode==="jpeg"',timeout=30000)
     assert await page.locator('#transport').count()==0
    elif kind=='offline_recovery':
     await page.goto(base+'/');await page.wait_for_function('frameMeta!==null && !cameraBusy',timeout=30000)
     episode=await page.evaluate('state.battle_id')
     await page.context.set_offline(True);await page.wait_for_timeout(1200);await page.context.set_offline(False)
     await page.wait_for_function('performance.now()-window.lastFrameAt<1000',timeout=15000)
     assert await page.evaluate('state.battle_id')==episode
    else:
     await page.goto(base+'/editor.html');await page.wait_for_function('state?.ready && frameMeta!==null',timeout=30000)
     rect=await page.locator('#view').bounding_box();await page.mouse.move(rect['x']+rect['width']*.3,rect['y']+rect['height']*.3);await page.mouse.down()
     await page.evaluate("window.dispatchEvent(new Event('blur'))")
     await page.wait_for_function('pointer===null',timeout=2000)
     await page.mouse.up()
    assert not errors,errors;checks.append({'case':kind,'passed':True,'browser_errors':errors})
   except Exception as e:checks.append({'case':kind,'passed':False,'failure':str(e),'browser_errors':errors})
   finally:await page.close()
  await browser.close()
 result={'passed':all(c['passed'] for c in checks),'checks':checks}
 (ROOT/'android-runtime/frontend-error-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
 assert result['passed'],result
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--base',default='http://127.0.0.1:8766');asyncio.run(run(parser.parse_args().base))
