"""Measure real browser presentation intervals for a stopped combat scene.

Usage: python verify_settlement_display.py path/to/report.json
The live battle is observed without issuing any combat commands.
"""
import asyncio,json,sys
from pathlib import Path
from playwright.async_api import async_playwright
async def main():
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True);page=await browser.new_page(viewport={'width':1600,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  await page.goto('http://127.0.0.1:8766/');await page.wait_for_function('frameMeta!==null');await page.wait_for_timeout(1000)
  await page.evaluate('window.times=[];window.ages=[];const originalPaint=paint;paint=()=>{const n=presented;originalPaint();if(presented>n){times.push(performance.now());ages.push(Date.now()-frameMeta.created*1000)}}')
  await page.wait_for_timeout(7000)
  report=await page.evaluate('({times,ages,transportMode,step:state.frame.step,ended:state.frame.ended})');ts=report.pop('times');ages=report.pop('ages');dt=sorted(b-a for a,b in zip(ts,ts[1:]));report.update(fps=(len(ts)-1)*1000/(ts[-1]-ts[0]),p95_frame_ms=dt[int(len(dt)*.95)],p95_age_ms=sorted(ages)[int(len(ages)*.95)],errors=errors)
  Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));await browser.close()
asyncio.run(main())
