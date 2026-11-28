"""Real browser selection/deployment/skills/spells/siege and display controls."""
import asyncio,json,urllib.request
from engine_runtime import ROOT,OUT
from serve_original_battle import Battle
from playwright.async_api import async_playwright
BASE='http://127.0.0.1:8766'
def api(path,value=None):
 req=urllib.request.Request(BASE+'/api/'+path,data=None if value is None else json.dumps(value).encode(),headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req,timeout=90))
async def main():
 scenario=json.loads((OUT/'th11-original-controls.json').read_text());scenario['battle_mode']='direct'
 await asyncio.to_thread(api,'create',{'scenario':scenario,'view_only':True})
 checks=[]
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True,args=['--no-sandbox']);page=await browser.new_page(viewport={'width':1600,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  await page.goto(BASE);await page.wait_for_function('frameMeta!==null && !cameraBusy && nativeCommit===null',timeout=60000)
  await page.evaluate('manuallyPaused=true')
  async def click(x,y):
   xy=await page.evaluate('([x,y])=>{const r=renderRect();return [r.left+x*r.width/1280,r.top+y*r.height/720]}',[x,y])
   await page.mouse.click(*xy);await page.evaluate('nativeInputChain');await page.wait_for_timeout(60)
  async def card(data):
   cards=await asyncio.to_thread(api,'original-controls');c=next(c for c in cards['cards'] if c['data']==data);x1,y1,x2,y2=c['bounds'];assert 0<(x1+x2)/2<1280
   await click((x1+x2)/2,(y1+y2)/2)
  async def world(x,y):
   projection=(await asyncio.to_thread(api,'projection'))['points'];point=Battle.world_to_screen(projection,{'x':x,'y':y});await click(point['x'],point['y'])
  async def verify(name,command,data=None):
   state=await asyncio.to_thread(api,'state');assert not state['error'],state['error'];c=state['commands'][-1]
   assert c['command_type']==command and c['result']==0,(name,c)
   if data is not None:assert c['data']==data,(name,c)
   checks.append({'name':name,'command':command,'result':0})
  await card(4000013);await world(1,24);await verify('troop',7885,4000013)
  await card(4000051);await world(1,24);await verify('donated siege',7885,4000051)
  await card(4000051);await verify('siege unload',7183)
  await asyncio.to_thread(api,'advance',{'steps':120,'view_only':True})
  s=await asyncio.to_thread(api,'state');assert sum(e['kind']==1 and e['data']==4000000 for e in s['frame']['entities'])==5
  checks.append({'name':'clan reinforcements released','count':5})
  for index,data in enumerate((28000000,28000001,28000002)):
   await card(data);await world(1,12+index*5);await verify('hero deployment',7641,data)
  await asyncio.to_thread(api,'advance',{'steps':60,'view_only':True})
  for data in (28000000,28000001,28000002):
   await card(data);await verify('hero ability',7060,data)
  for data in (26000002,26000001):
   await card(data);await world(5,22);await verify('spell',7739,data)
  await page.wait_for_function('state.frame.step>0')
  step=(await asyncio.to_thread(api,'view-state'))['frame']['step']
  await page.click('#step');await page.wait_for_function('(n)=>state.frame.step===n',arg=step+1)
  await page.click('#fast');await page.wait_for_function('(n)=>state.frame.step===n && !busy',arg=step+121)
  await page.click('#play');await page.wait_for_function('playing && state.frame.step>'+str(step+121))
  await page.click('#play');await page.wait_for_function('!playing && !playPending')
  checks.append({'name':'step, advance120, play/pause','passed':True})
  before=await asyncio.to_thread(api,'state')
  for width in (390,768,1600):
   await page.set_viewport_size({'width':width,'height':1100});await page.wait_for_timeout(200)
   assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth+2'),('overflow',width)
  await page.locator('#fullscreen').click();await page.wait_for_function('document.fullscreenElement!==null')
  await page.evaluate('document.exitFullscreen()');await page.wait_for_function('document.fullscreenElement===null')
  after=await asyncio.to_thread(api,'state');assert before['frame']==after['frame'] and before['commands']==after['commands']
  assert not errors,errors
  result={'passed':True,'checks':checks,'responsive_widths':[390,768,1600],'fullscreen_passed':True,'display_controls_preserve_battle':True,'browser_errors':errors}
  (ROOT/'android-runtime/frontend-combat-actions.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);await browser.close()
if __name__=='__main__':asyncio.run(main())
