"""Verify spell replay and queued deployments while native MJPEG playback runs."""
import asyncio,json,time,gzip,urllib.request
from pathlib import Path
from playwright.async_api import async_playwright

URL='http://127.0.0.1:8766/api/'
def api(path,value=None):
 req=urllib.request.Request(URL+path,data=json.dumps(value).encode() if value is not None else None,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=120) as response:return json.load(response)

async def main():
 from probe_first_battle import SCENARIO
 presets=json.loads((Path(__file__).parent/'international-18.647.5/matrix/manifest.json').read_text());presets['default_layout']=SCENARIO;case=next(c for c in presets['cases'] if c['id']=='spell-26000002-level-3')
 api('create',{'scenario':dict(case,layout=case.get('layout',presets['default_layout']))})
 api('play',{'playing':True,'demo':True})
 deadline=time.monotonic()+60
 while time.monotonic()<deadline:
  s=api('live-state')
  if s['error']:raise RuntimeError(s['error'])
  if s['frame']['ended']:break
  await asyncio.sleep(.25)
 else:raise RuntimeError('Spell playback did not finish')
 export=api('export');ref=json.load(gzip.open('native-engine-research/international-18.647.5/android-spell-26000002-level-3-comparison.json.gz'))['frames']
 assert export['frames']==ref
 result={'rage_replay_frames_equal':True,'rage_frames':len(ref),'rage_commands':len(export['commands'])}
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True)
  page=await browser.new_page(viewport={'width':1440,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  await page.goto(URL.replace('/api/','/'));await page.wait_for_function('state!==null')
  await page.click('#create');await page.wait_for_function('!creating && state && state.frame.step===0',timeout=120000)
  await page.click('#play');await page.wait_for_function('playing && !playPending')
  await page.locator('#army button').first.click()
  assert '/api/stream' in await page.locator('#frame').get_attribute('src')
  await page.fill('#quantity','3');await page.click('#deploy')
  await page.wait_for_function('state.commands.length===3',timeout=30000)
  await page.click('#play');await page.wait_for_function('!playing && !playPending')
  s=api('state');clock=s['frame']['clock'];await page.wait_for_timeout(400)
  assert api('state')['frame']['clock']==clock
  assert all(c['result']==0 for c in s['commands'])
  assert s['frame']['inventory'][0]['count']==17
  result.update(queued_deployments_accepted=3,pause_stops_native_clock=True,selecting_army_preserves_stream=True,browser_errors=errors);assert not errors,errors
  await page.screenshot(path='android-runtime/stream-controls-browser.png',full_page=True)
  await browser.close()
 Path('android-runtime/stream-controls-verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':asyncio.run(main())
