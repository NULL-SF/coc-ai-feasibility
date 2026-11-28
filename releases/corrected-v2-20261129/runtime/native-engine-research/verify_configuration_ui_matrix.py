"""All-TH actual form saves, dirty controls and failed request recovery."""
import asyncio,json
from engine_runtime import ROOT
from playwright.async_api import async_playwright
BASE='http://127.0.0.1:8766'
async def run():
 checks=[];errors=[]
 async with async_playwright() as p:
  browser=await p.chromium.launch(args=['--no-sandbox']);page=await browser.new_page(viewport={'width':1450,'height':1050});page.on('pageerror',lambda e:errors.append(str(e)))
  await page.goto(BASE+'/configuration.html');await page.wait_for_function('report?.known_bounds_passed && !pending',timeout=180000)
  for th in range(1,19):
   await page.select_option('#townhall',str(th))
   if await page.evaluate('report.townhall')!=th:assert await page.locator('#apply').is_disabled()
   await page.click('#maximize');await page.wait_for_function(f'!pending && report.townhall==={th}')
   initial=await page.evaluate('scenario')
   # Trigger real form collection, including inactive hero equipment fields.
   await page.locator('input[data-group="army"][data-data="4000000"]').fill('1');assert await page.locator('#apply').is_disabled();assert await page.locator('#download').is_disabled()
   await page.click('#setComposition');await page.wait_for_function('!pending');assert await page.locator('#status').get_attribute('data-error')=='false',(th,await page.locator('#status').inner_text())
   current=await page.evaluate('scenario');assert current['army']==[dict(initial['army'][0],count=1)]
   assert current['layout']==initial['layout']
   assert await page.locator('#apply').is_enabled()
   # Dirty data must stay blocked even when selecting another TH then returning.
   await page.locator('input[data-group="army"][data-data="4000000"]').fill('2');await page.select_option('#townhall','2' if th==1 else '1');await page.select_option('#townhall',str(th));assert await page.locator('#apply').is_disabled()
   await page.click('#setComposition');await page.wait_for_function('!pending');assert await page.locator('#apply').is_enabled()
   if th>=17:
    ident=await page.evaluate('report.objects.find(o=>o.data===1000079).id');await page.select_option('#object',str(ident));assert await page.locator('#modeRow').is_visible()
    assert await page.locator('#mode option').all_text_contents()==['远程','速射']
    for value in ['true','false']:
     await page.select_option('#mode',value);await page.click('#setMode');await page.wait_for_function('!pending');assert await page.evaluate(f'scenario.layout.buildings.find(o=>o.data===1000079).attack_mode==={value}')
    ident=await page.evaluate('report.objects.find(o=>o.data===1000089).id');await page.select_option('#object',str(ident));assert await page.locator('#aim').get_attribute('step')=='90';assert await page.locator('#aim').get_attribute('max')=='270'
    await page.locator('#aim').fill('270');await page.click('#setAim');await page.wait_for_function('!pending');assert await page.evaluate('scenario.layout.buildings.find(o=>o.id===+'+str(ident)+').aim_angle')==270
   checks.append({'townhall':th,'form_save_exact':True,'dirty_protection':True});print('UI TH',th,'passed',flush=True)
  # Invalid quantity rejected locally, failed HTTP save preserves inputs and draft.
  field=page.locator('input[data-group="army"][data-data="4000000"]');await field.fill('1.5');await page.click('#setComposition');assert await page.locator('#status').get_attribute('data-error')=='true';assert await page.locator('#apply').is_disabled()
  await field.fill('3');before=await page.evaluate('scenario')
  async def reject(route):await route.fulfill(status=400,content_type='application/json',body='{"error":"audit simulated rejection"}')
  await page.route('**/api/configuration/edit',reject);await page.click('#setComposition');await page.wait_for_function('!pending');assert await page.evaluate('scenario')==before;assert await field.input_value()=='3';assert await page.locator('#apply').is_disabled()
  await page.unroute('**/api/configuration/edit',reject);await page.click('#setComposition');await page.wait_for_function('!pending && scenario.army[0].count===3');assert await page.locator('#apply').is_enabled()
  for endpoint in ['create','editor/create']:
   async def reject_load(route):await route.fulfill(status=502,content_type='text/html',body='<!DOCTYPE html>gateway failure')
   await page.route('**/api/'+endpoint,reject_load);await page.click('#apply' if endpoint=='create' else '#openEditor');await page.wait_for_function('!pending');assert '非 JSON' in await page.locator('#status').inner_text();assert await page.locator('#apply').is_enabled();await page.unroute('**/api/'+endpoint,reject_load)
  assert not errors,errors
  out={'passed':True,'townhalls':checks,'fraction_rejected':True,'failed_save_preserves_draft':True,'retry_save_passed':True,'battle_and_editor_html_error_recovered':True,'browser_errors':errors};(ROOT/'android-runtime/configuration-audit/ui-matrix.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True);await browser.close()
if __name__=='__main__':asyncio.run(run())
