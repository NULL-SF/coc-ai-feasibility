"""Native LayoutsWindow X must leave the isolated editor, without loading its layout into battle."""
import asyncio,json
from pathlib import Path
from playwright.async_api import async_playwright
BASE='http://127.0.0.1:8766'
OUT=Path(__file__).resolve().parents[1]/'android-runtime/editor-close-audit'
async def main():
 OUT.mkdir(exist_ok=True)
 async with async_playwright() as p:
  browser=await p.chromium.launch(args=['--no-sandbox']);page=await browser.new_page(viewport={'width':1600,'height':1100});errors=[];records=[]
  page.on('pageerror',lambda e:errors.append(str(e)))
  async def get(path):
   r=await page.request.get(BASE+'/api/'+path);v=await r.json();assert r.ok,v;return v
  before=(await get('scenario'))['scenario'];editor=(await get('editor/state'))
  assert editor['ready'] and not editor['editor_closed'],editor
  async def click(x,y):
   await page.locator('#view').scroll_into_view_if_needed();r=await page.locator('#view').bounding_box()
   await page.mouse.click(r['x']+x*r['width']/1280,r['y']+y*r['height']/720);await page.wait_for_timeout(700)
  await page.goto(BASE+'/editor.html');await page.wait_for_function('frameMeta && inputToken')
  if editor['editing']:
   await click(1170,451)
   if (await get('editor/state'))['editing']:await click(760,450)
  await page.wait_for_function('state && !state.editing && !state.editor_closed')
  assert '/editor.html' in page.url,'Cancel must keep the native layouts dialog'
  records.append('cancel_keeps_layout_dialog')
  committed=(await get('editor/export'))['scenario']['layout']
  await page.locator('#view').screenshot(path=str(OUT/'fixed-before-close.png'))
  await click(1230,48);await page.wait_for_url('**/original.html',timeout=10000)
  assert (await get('editor/state'))['editor_closed'];records.append('native_x_returns_to_battle_page')
  assert (await get('scenario'))['scenario']==before;records.append('battle_configuration_unchanged')
  assert (await get('editor/export'))['scenario']['layout']==committed;records.append('saved_editor_layout_unchanged')
  # A bookmarked closed editor must not expose the orphaned editor HUD.
  await page.goto(BASE+'/editor.html?session='+editor['battle_id']);await page.wait_for_url('**/original.html',timeout=10000);records.append('closed_editor_reload_returns_to_battle_page')
  await page.wait_for_function('chosen && !busy && !creating',timeout=30000)
  await page.click('#openLayout');await page.wait_for_url('**/editor.html?session=*',timeout=60000);await page.wait_for_function('state?.editing && frameMeta && inputToken',timeout=15000)
  records.append('reenter_from_battle_page_opens_fresh_editor')
  await click(1170,451)
  if (await get('editor/state'))['editing']:await click(760,450)
  await page.wait_for_function('state && !state.editing && !state.editor_closed')
  assert '/editor.html' in page.url;records.append('cancel_after_reentry_keeps_layout_dialog')
  assert (await get('scenario'))['scenario']==before
  assert not errors,errors
  result={'passed':True,'checks':records,'browser_errors':errors,'navigation_is_host_integration':True}
  (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False));await browser.close()
asyncio.run(main())
