"""Actual one-click mode switching and command receipts on the live service."""
import asyncio,json,urllib.request
from engine_runtime import ROOT
from playwright.async_api import async_playwright
BASE='http://127.0.0.1:8766'

def post(path,value):
 req=urllib.request.Request(BASE+'/api/'+path,json.dumps(value).encode(),{'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req,timeout=60))

async def run():
 report={'passed':False,'errors':[],'switches':[]}
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True);page=await browser.new_page(viewport={'width':1600,'height':1100})
  page.on('pageerror',lambda e:report['errors'].append(str(e)))
  try:
   await page.goto(BASE);await page.wait_for_function('state?.mode_info?.battle_mode==="clan_war" && frameMeta!==null && !creating && !cameraBusy',timeout=150000)
   pid=await page.evaluate('state.pid')
   for button,mode,level in [('directMode','direct',1),('warMode','clan_war',5)]:
    previous=await page.evaluate('state.battle_id');await page.click('#'+button)
    await page.wait_for_function('([previous,mode])=>state?.battle_id!==previous && state?.mode_info?.battle_mode===mode && !creating && !cameraBusy && frameMeta?.battle_id===state.battle_id',arg=[previous,mode],timeout=60000)
    assert await page.evaluate('state.pid')==pid
    assert await page.evaluate('state.mode_info.native_level_mode')==level
    report['switches'].append({'mode':mode,'resident_pid':pid,'native_mode':level})
   commands=[{'kind':'troop','data':4000013,'x':1,'y':9,'offset':0},{'kind':'troop','data':4000013,'x':1,'y':11,'offset':1}]
   value=post('advance',{'steps':2,'actions':commands,'view_only':True})
   assert [(c['y'],c['clock'],c['result']) for c in value['commands'][-2:]]==[(9,0,0),(11,1,0)],value['commands']
   report['distinct_command_receipts']=value['commands'][-2:]
   # Leave a fresh war scene for the user, with native overview and all troops.
   previous=await page.evaluate('state.battle_id');await page.click('#warMode')
   await page.wait_for_function('previous=>state?.battle_id!==previous && !creating && !cameraBusy && frameMeta?.battle_id===state.battle_id',arg=previous,timeout=60000)
   await page.screenshot(path=str(ROOT/'android-runtime/war-audit/live-browser.png'),full_page=True)
   assert not report['errors'];report['passed']=True
  finally:
   (ROOT/'android-runtime/war-audit/browser-verification.json').write_text(json.dumps(report,indent=2)+'\n');await browser.close()
 print(json.dumps(report),flush=True)

if __name__=='__main__':asyncio.run(run())
