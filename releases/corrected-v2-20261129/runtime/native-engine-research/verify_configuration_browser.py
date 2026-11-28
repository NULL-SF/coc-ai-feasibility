"""Real full-profile UI: fixed levels, composition, failures, export and reload."""
import asyncio,json
from pathlib import Path
from playwright.async_api import async_playwright
from engine_runtime import ROOT

async def run():
 report={'passed':False,'errors':[]}
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True,args=['--no-sandbox']);page=await browser.new_page(viewport={'width':1600,'height':1100})
  page.on('pageerror',lambda e:report['errors'].append(str(e)))
  await page.goto('http://127.0.0.1:8766/configuration.html');await page.wait_for_function('report?.known_bounds_passed===true',timeout=120000)
  assert await page.locator('#townhall option').count()==18
  if await page.evaluate('report.townhall')!=11:
   await page.select_option('#townhall','11');await page.click('#maximize');await page.wait_for_function('!pending && report.townhall===11')
  assert await page.evaluate('scenario.configuration_policy')=='full-attack-defense-v1'
  assert await page.locator('#setLevel').count()==0 and await page.locator('#heroLevel').count()==0
  # Real changed inputs must not allow loading/exporting the stale composition.
  fields=page.locator('input[data-group="army"]')
  for el in await fields.all():await el.fill('0')
  barb=page.locator('input[data-group="army"][data-data="4000000"]');await barb.fill('261')
  assert await page.locator('#apply').is_disabled() and await page.locator('#download').is_disabled()
  await page.click('#setComposition');await page.wait_for_function('!pending && document.getElementById("status").dataset.error==="true"')
  assert '261' in await page.locator('#status').inner_text()
  await barb.fill('100');await page.click('#setComposition');await page.wait_for_function('!pending && scenario.army.length===1 && scenario.army[0].count===100')
  assert await page.evaluate('scenario.army[0].level')==8
  # Defensive reinforcements take the native receiving cap, ignoring input levels.
  for el in await page.locator('input[data-group="defender"]').all():await el.fill('0')
  await page.locator('input[data-group="defender"][data-data="4000000"]').fill('10')
  await page.click('#setComposition');await page.wait_for_function('!pending && scenario.defender.castle_used===10')
  assert await page.evaluate('scenario.defender.alliance_units[0].lvl')==8
  await page.select_option('#townhall','5');await page.click('#maximize');await page.wait_for_function('!pending && report.townhall===5')
  assert await page.evaluate('report.objects.filter(o=>o.data===1000008).length')==3
  assert await page.evaluate('report.objects.some(o=>o.name==="Eagle Artillery")') is False
  await page.select_option('#townhall','11');await page.click('#maximize');await page.wait_for_function('!pending && report.townhall===11')
  assert await page.evaluate('report.full_configuration.capacities.army')==260
  for width in (390,768,1600):
   await page.set_viewport_size({'width':width,'height':1100});await page.wait_for_timeout(100)
   assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth+2'),width
  await page.click('#random');await page.wait_for_function('!pending && scenario.layout_seed===123')
  expected=await page.evaluate('scenario')
  async with page.expect_download() as d:await page.click('#download')
  downloaded=await d.value;assert json.loads(Path(await downloaded.path()).read_text())==expected
  await page.screenshot(path=str(ROOT/'android-runtime/full-configuration-browser.png'),full_page=True)
  await page.click('#apply');await page.wait_for_url('http://127.0.0.1:8766/',timeout=150000)
  await page.wait_for_function('state?.frame && frameMeta!==null',timeout=120000)
  assert await page.evaluate('chosen')==expected
  assert await page.evaluate('state.error') is None
  # A saved native layout must come back from the editor, not the old battle.
  await page.goto('http://127.0.0.1:8766/configuration.html');await page.wait_for_function('report?.known_bounds_passed===true')
  await page.click('#openEditor');await page.wait_for_url('**/editor.html*',timeout=150000)
  await page.wait_for_function('state?.editing && frameMeta!==null && inputToken!==null',timeout=120000)
  await page.wait_for_timeout(1200)
  async def native_click(x,y):
   rect=await page.locator('#view').bounding_box();await page.mouse.click(rect['x']+x*rect['width']/1280,rect['y']+y*rect['height']/720);await page.wait_for_timeout(350)
  await native_click(1170,392);await native_click(760,450)
  await page.wait_for_function('state?.ready && !state.editing',timeout=30000)
  saved=await (await page.request.get('http://127.0.0.1:8766/api/editor/export')).json()
  assert saved['scenario']['configuration_policy']=='full-attack-defense-v1',saved
  await page.click('#configure');await page.wait_for_url('**/configuration.html?source=editor*')
  await page.wait_for_function('report?.known_bounds_passed===true')
  current=await page.evaluate('scenario')
  for group in ('buildings','traps','heroFlags'):
   assert [(b['data'],b['x'],b['y']) for b in current['layout'][group]]==[(b['data'],b['x'],b['y']) for b in saved['scenario']['layout'][group]]
  report['native_editor_configuration_roundtrip']=True
  assert not report['errors'];report.update(passed=True,fixed_levels=True,dirty_draft_protected=True,overflow_rejected=True,
    donation_levels_maximized=True,townhall_switch_stock_checked=True,responsive_widths=[390,768,1600],download_exact=True,native_reload_exact=True)
  (ROOT/'android-runtime/defense-configuration-browser-verification.json').write_text(json.dumps(report,indent=2)+'\n')
  print(json.dumps(report),flush=True);await browser.close()
if __name__=='__main__':asyncio.run(run())
