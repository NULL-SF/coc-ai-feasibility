"""Regression for saved/empty native slots and the unsupported online war entry. Requires a committed editor."""
import asyncio,json,time
from pathlib import Path
from playwright.async_api import async_playwright
OUT=Path(__file__).resolve().parents[1]/'android-runtime/editor-slot-window-audit';OUT.mkdir(exist_ok=True)
async def main():
 async with async_playwright() as pw:
  browser=await pw.chromium.launch(args=['--no-sandbox']);page=await browser.new_page(viewport={'width':1600,'height':1100});errors=[];records=[]
  page.on('pageerror',lambda e:errors.append(str(e)))
  async def get(path):
   r=await page.request.get('http://127.0.0.1:8766/api/editor/'+path);v=await r.json();assert r.ok,v;return v
  before=await get('export');(OUT/'before.json').write_text(json.dumps(before,indent=2))
  await page.goto('http://127.0.0.1:8766/editor.html');await page.wait_for_function('state?.ready && frameMeta && inputToken')
  async def click(x,y):
   r=await page.locator('#view').bounding_box();await page.mouse.click(r['x']+x*r['width']/1280,r['y']+y*r['height']/720)
   await page.wait_for_function('!sending && !queue.length');await page.wait_for_timeout(650)
  async def capture(name):
   v=await get('state');last=await page.evaluate('frameMeta.revision');await page.wait_for_function('(r)=>frameMeta && frameMeta.revision>r',arg=last,timeout=5000)
   await page.locator('#view').screenshot(path=str(OUT/(name+'.png')));records.append({'name':name,**v});return v
  async def cancel():
   await click(1170,451)
   if (await get('state'))['editing']:await click(760,450)
   await page.wait_for_function('!state.editing',timeout=8000)
  try:
   assert not (await get('state'))['editing'],'Do not interrupt an unsaved layout'
   await click(810,135)
   assert '战争阵型入口已暂停' in await page.locator('#error').inner_text()
   assert (await get('state'))['ready'] and not (await get('state'))['error']
   await capture('unsupported-war-entry-rejected')
   await click(640,380);await capture('selected-empty-slot')
   await click(435,666);await page.wait_for_function('state.editing',timeout=8000);await capture('empty-slot-editing')
   await cancel();await capture('empty-slot-cancel')
   await click(250,370);await click(435,666);await page.wait_for_function('state.editing',timeout=8000);await capture('active-slot-editing')
   await cancel();await capture('active-slot-cancel')
   after=await get('export');assert after['scenario']['layout']==before['scenario']['layout'],'Saved layout changed'
   assert not errors,errors
   result={'passed':True,'checks':records,'browser_errors':errors,'saved_layout_preserved':True};(OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps({'passed':True,'checks':len(records),'saved_layout_preserved':True}))
  finally:await browser.close()
asyncio.run(main())
