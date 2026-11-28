"""Check automatic play, burst clicks, fast receipts, and explicit pause."""
import asyncio,json,time
from pathlib import Path
from playwright.async_api import async_playwright
async def main():
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True);page=await browser.new_page(viewport={'width':1440,'height':1100})
  errors=[];page.on('pageerror',lambda e:errors.append(str(e)));sent={};receipts=[]
  page.on('request',lambda req:sent.__setitem__(req,time.perf_counter()) if req.url.endswith('/api/enqueue') else None)
  page.on('response',lambda resp:receipts.append((time.perf_counter()-sent[resp.request])*1000) if resp.request in sent else None)
  await page.goto('http://127.0.0.1:8766');await page.wait_for_function('state!==null')
  await page.click('#create');await page.wait_for_function('!creating && state.frame.step===0',timeout=120000)
  assert not await page.evaluate('playing')
  await page.evaluate("""window.deployClickedAt=0;window.nativeAckSeenAt=0;document.querySelector('#frame').addEventListener('click',()=>{if(!window.deployClickedAt)window.deployClickedAt=performance.now()},{capture:true});const previousShow=show;window.show=function(...args){const result=previousShow(...args);if(window.deployClickedAt&&!window.nativeAckSeenAt&&state.commands.length)window.nativeAckSeenAt=performance.now();return result;};void 0;""")
  rect=await page.locator('#frame').bounding_box()
  for _ in range(3):await page.locator('#frame').click(position={'x':rect['width']*300/1280,'y':rect['height']*400/720},no_wait_after=True)
  await page.wait_for_function('playing && state.commands.length===3',timeout=30000)
  assert await page.evaluate('state.frame.inventory[0].count')==17
  assert await page.evaluate('state.commands.every(c=>c.result===0)')
  await page.evaluate('window.originalArmyButton=document.querySelector("#army button")');await page.wait_for_timeout(600)
  assert await page.evaluate('window.originalArmyButton===document.querySelector("#army button")')
  await page.click('#play');await page.wait_for_function('!playing && !playPending')
  start=await page.evaluate('state.frame.step')
  await page.click('#deploy');await page.wait_for_function('!busy && state.commands.length===4')
  assert not await page.evaluate('playing')
  assert await page.evaluate('state.frame.step')==start+1
  await page.wait_for_timeout(400);assert await page.evaluate('state.frame.step')==start+1
  native_ms=await page.evaluate('window.nativeAckSeenAt-window.deployClickedAt');assert 0<native_ms<500,native_ms
  assert receipts and max(receipts)<250,receipts
  assert not errors,errors
  result={'automatic_play_on_first_deployment':True,'burst_clicks_accepted':3,'explicit_pause_preserved':True,'army_button_identity_stable':True,'enqueue_http_receipt_ms':receipts,'first_original_command_observed_ms':native_ms,'browser_errors':errors}
  Path('android-runtime/deploy-responsiveness.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
  await page.screenshot(path='android-runtime/deploy-responsiveness.png',full_page=True)
  await browser.close()
if __name__=='__main__':asyncio.run(main())
