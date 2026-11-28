"""Read-only browser checks for the training dashboard, desktop and narrow view."""
import asyncio,json
from pathlib import Path
from playwright.async_api import async_playwright
OUT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors/monitor-verification')
async def main():
 OUT.mkdir(exist_ok=True);errors=[];checks=[]
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True,args=['--no-sandbox']);page=await browser.new_page(viewport={'width':1440,'height':1050});page.on('pageerror',lambda e:errors.append(str(e)))
  await page.goto('http://127.0.0.1:8766/attack-model-research.html');await page.wait_for_selector('#quality-charts svg')
  assert await page.locator('#quality-charts svg').count()==6
  assert await page.locator('#overview .card').count()==2
  for tab,count in [('quality',6),('ppo',11),('speed',6),('actions',6)]:
   await page.locator(f'button[data-tab="{tab}"]').click();await page.wait_for_timeout(100)
   actual=await page.locator(f'#{tab} svg').count();assert actual==count,(tab,actual)
   await page.screenshot(path=str(OUT/(tab+'-desktop.png')),full_page=True)
   checks.append(dict(tab=tab,charts=actual))
  await page.locator('button[data-tab="quality"]').click()
  await page.select_option('#axis','train_battles');assert '有效训练场次' in await page.locator('#q-three svg').text_content()
  await page.select_option('#axis','wall_minutes');assert '累计墙钟分钟' in await page.locator('#q-three svg').text_content()
  await page.select_option('#smooth','raw');await page.uncheck('#short');assert await page.locator('#q-three .legend span').count()==2
  await page.check('#short');await page.select_option('#axis','version');await page.select_option('#smooth','both')
  await page.locator('#q-three svg').hover(position={'x':180,'y':90});assert await page.locator('#q-three .tooltip').is_visible()
  async with page.expect_download() as info:await page.locator('#export').click()
  download=await info.value;await download.save_as(str(OUT/'curves.csv'));assert (OUT/'curves.csv').stat().st_size>1000
  await page.set_viewport_size({'width':390,'height':844});await page.wait_for_timeout(100)
  overflow=await page.evaluate('document.documentElement.scrollWidth>innerWidth');assert not overflow
  await page.screenshot(path=str(OUT/'quality-mobile.png'),full_page=True)
  for tab in ['ppo','speed','actions']:
   await page.locator(f'button[data-tab="{tab}"]').click();assert not await page.evaluate('document.documentElement.scrollWidth>innerWidth')
  assert not errors,errors
  report=dict(passed=True,checks=checks,axis_filters=True,smoothing=True,run_filter=True,tooltips=True,csv_download=True,mobile_overflow=False,javascript_errors=errors)
  (OUT/'browser-check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
  await browser.close()
if __name__=='__main__':asyncio.run(main())
