"""Check validation replay listing and playback in the existing display."""
import asyncio,json
from pathlib import Path
from playwright.async_api import async_playwright
OUT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors/validation-replay-verification')
async def main():
 OUT.mkdir(exist_ok=True);errors=[]
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True,args=['--no-sandbox']);page=await browser.new_page(viewport={'width':1440,'height':1000});page.on('pageerror',lambda e:errors.append(str(e)))
  await page.goto('http://127.0.0.1:8766/ai-replays.html');await page.wait_for_function("document.querySelectorAll('#list section').length===8")
  assert await page.locator('#summary').text_content()=='8局 · 三星 4局'
  labels=await page.locator('#list section > p').all_text_contents();assert all('验证集' in s for s in labels)
  assert any('2星' in s for s in labels)
  await page.screenshot(path=str(OUT/'validation-list.png'),full_page=True)
  link=await page.locator('#list section a').first.get_attribute('href')
  await page.goto('http://127.0.0.1:8766/'+link)
  await page.wait_for_function("activeAIReplay?.split==='validation' && state?.frame?.step>8 && !creating",timeout=90000)
  await page.evaluate('startPlayback(false,false)');await page.wait_for_function('!playing && !playPending',timeout=30000)
  playback=await page.evaluate('({step:state.frame.step,replay:activeAIReplay.id,info:document.getElementById("replayInfo").textContent,error:state.error,commands:state.commands})')
  assert not playback.get('error');assert '记录：3星 100%' in playback['info']
  await page.screenshot(path=str(OUT/'validation-playing.png'),full_page=True)
  assert not errors,errors
  (OUT/'browser-check.json').write_text(json.dumps(dict(passed=True,validation_count=8,three_stars=4,playback=playback,errors=errors),ensure_ascii=False,indent=2));print(json.dumps(dict(passed=True,playback=playback,errors=errors),ensure_ascii=False))
  await browser.close()
if __name__=='__main__':asyncio.run(main())
