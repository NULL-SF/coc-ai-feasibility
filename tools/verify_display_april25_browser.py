"""Observe live playback and check engine-failure presentation locally."""
import asyncio,json
from pathlib import Path
from playwright.async_api import async_playwright

async def main():
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True,args=['--no-sandbox'])
  page=await browser.new_page();errors=[]
  page.on('pageerror',lambda e:errors.append(str(e)))
  await page.goto('http://127.0.0.1:8766/')
  await page.wait_for_function('state?.frame && presented>2',timeout=60000)
  read='({step:state.frame.step,frames:presented,id:state.battle_id,error:state.error,ended:state.frame.ended})'
  before=await page.evaluate(read);await page.wait_for_timeout(5000)
  after=await page.evaluate(read)
  assert before['id']==after['id'] and not after['error'],(before,after)
  assert after['frames']>before['frames'],(before,after)
  assert after['step']>before['step'] or after['ended'],(before,after)
  failure=await page.evaluate("""()=>{engineError('test native failure');return {
   connection:$('connection').textContent,status:$('status').textContent,
   streamStopped:streamAbort===null}}""")
  assert failure['connection']=='展示异常' and '战斗已停止' in failure['status'] and failure['streamStopped'],failure
  assert not errors,errors
  report=dict(passed=True,before=before,after=after,failure_presentation=failure,errors=errors)
  Path('runs/attack-model-research-20261119-max/fixed-army-anchors/display-crash-april25/browser-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
  print(json.dumps(report,ensure_ascii=False));await browser.close()
if __name__=='__main__':asyncio.run(main())
