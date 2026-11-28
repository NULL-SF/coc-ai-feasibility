"""Download authoring drafts and explicitly load a committed original layout."""
import asyncio,json
from pathlib import Path
from playwright.async_api import async_playwright
from engine_runtime import ROOT
async def run():
 async with async_playwright() as p:
  b=await p.chromium.launch(headless=True,args=['--no-sandbox']);page=await b.new_page(viewport={'width':1500,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  await page.goto('http://127.0.0.1:8766/configuration.html');await page.wait_for_function('report?.known_bounds_passed===true')
  expected=await page.evaluate('scenario')
  async with page.expect_download() as d:await page.click('#download')
  downloaded=await d.value;assert json.loads(Path(await downloaded.path()).read_text())==expected
  await page.click('#maximize');await page.wait_for_function('!pending && scenario.level_profile?.equipment_maximized===true')
  assert await page.evaluate('report.known_bounds_passed && !report.training_eligible')
  await page.locator('input[data-group="defender"][data-data="4000000"]').fill('1000');await page.click('#setComposition');await page.wait_for_function('!pending && document.getElementById("status").dataset.error==="true"')
  await page.goto('http://127.0.0.1:8766/editor.html');await page.wait_for_function('state?.ready && !state.editing && frameMeta!==null',timeout=30000)
  response=await page.request.get('http://127.0.0.1:8766/api/editor/export');expected=(await response.json())['scenario']
  async with page.expect_download() as d:await page.click('#export')
  downloaded=await d.value;assert json.loads(Path(await downloaded.path()).read_text())==expected
  for width in (390,768,1500):
   await page.set_viewport_size({'width':width,'height':1100});await page.wait_for_timeout(100)
   assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth+2'),('editor overflow',width)
  await page.click('#battle');await page.wait_for_url('**/original.html',timeout=90000)
  await page.wait_for_function('frameMeta!==null && state?.frame?.step===0',timeout=30000)
  assert await page.evaluate('chosen')==expected;assert await page.evaluate('state.error') is None
  async with page.expect_download() as d:await page.click('#export')
  downloaded=await d.value;journal=json.loads(Path(await downloaded.path()).read_text())
  assert journal['scenario']==expected and len(journal['frames'])==1 and journal['commands']==[]
  assert not errors,errors
  report={'passed':True,'configuration_download_exact':True,'full_profile_validated':True,'reinforcement_overflow_rejected':True,'editor_download_exact':True,'editor_load_battle_exact':True,'battle_journal_download_validated':True,'editor_responsive_widths':[390,768,1500],'browser_errors':errors}
  (ROOT/'android-runtime/frontend-exports-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True);await b.close()
if __name__=='__main__':asyncio.run(run())
