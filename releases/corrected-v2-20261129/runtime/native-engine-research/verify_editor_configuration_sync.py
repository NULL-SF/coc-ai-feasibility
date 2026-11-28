"""Real native Save must synchronize one current attack/defense configuration."""
import asyncio,json
from copy import deepcopy
from pathlib import Path
from playwright.async_api import async_playwright
from serve_original_battle import Battle
BASE='http://127.0.0.1:8766'
OUT=Path(__file__).resolve().parents[1]/'android-runtime/editor-sync-audit'
async def main():
 OUT.mkdir(exist_ok=True);checks=[];errors=[]
 async with async_playwright() as p:
  browser=await p.chromium.launch(args=['--no-sandbox']);page=await browser.new_page(viewport={'width':1600,'height':1200});page.on('pageerror',lambda e:errors.append(str(e)))
  async def api(path,value=None,accepted=True):
   r=await page.request.get(BASE+'/api/'+path,timeout=180000) if value is None else await page.request.post(BASE+'/api/'+path,data=value,timeout=180000)
   v=await r.json()
   if accepted:assert r.ok,(path,v)
   return v
  backup=(await api('scenario'))['scenario'];(OUT/'fixture-backup.json').write_text(json.dumps(backup,indent=2))
  # Keep the user's fixture layout, but make composition preservation observable.
  fixture=deepcopy(backup);fixture['army'][0]['count']=17
  async def click(x,y):
   await page.locator('#view').scroll_into_view_if_needed();r=await page.locator('#view').bounding_box();await page.mouse.click(r['x']+x*r['width']/1280,r['y']+y*r['height']/720);await page.wait_for_timeout(350)
  async def stable():await page.wait_for_function('state?.ready && !state.editing && !syncing && !syncPromise',timeout=20000)
  async def cancel():
   await click(1170,451)
   if (await api('editor/state'))['editing']:await click(760,450)
   await stable()
  async def move(target):
   await page.click('#fit');await page.wait_for_function('!cameraBusy && frameMeta?.camera_revision===state?.camera_revision');await page.wait_for_timeout(400)
   objects=await api('editor/objects');th=next(o for o in objects if o['data']==1000001);r=await page.locator('#view').bounding_box();x=(th['bounds'][0]+th['bounds'][2])/2;y=(th['bounds'][1]+th['bounds'][3])/2+3
   src=next(o for o in (await api('scenario'))['scenario']['layout']['buildings'] if o['data']==1000001)
   projection=(await api('editor/projection'))['points'];a=Battle.world_to_screen(projection,src);z=Battle.world_to_screen(projection,{'x':target[0],'y':target[1]})
   point=lambda x,y:(r['x']+x*r['width']/1280,r['y']+y*r['height']/720)
   await click(x,y);assert (await api('editor/controls'))['selected']==1000001,('Town Hall not selected',th)
   await page.mouse.move(*point(x,y));await page.mouse.down();await page.wait_for_timeout(80);await page.mouse.move(*point(x+z['x']-a['x'],y+z['y']-a['y']),steps=14);await page.wait_for_timeout(100);await page.mouse.up();await page.wait_for_timeout(500)
  try:
   created=await api('create',{'scenario':fixture,'view_only':True});initial_id=created['battle_id']
   await page.goto(BASE+'/original.html');await page.wait_for_function('chosen && !busy && !creating')
   transformations=[]
   async def count(route):transformations.append(route.request.url);await route.continue_()
   await page.route('**/api/configuration/edit',count)
   await page.click('#openLayout');await page.wait_for_url('**/editor.html?session=*',timeout=60000);await page.wait_for_function('frameMeta && inputToken && state.editing');await page.wait_for_timeout(800)
   assert not transformations,'Same TH editor unexpectedly regenerated full configuration'
   checks.append('same_townhall_entry_uses_current_configuration_without_rebuilding_it')
   await cancel();assert (await api('state'))['battle_id']==initial_id;checks.append('unchanged_cancel_does_not_restart_battle')
   await click(435,666);await page.wait_for_function('state.editing');await page.wait_for_timeout(700);await move((9,37));await page.locator('#view').screenshot(path=str(OUT/'drag-before-save.png'));await click(1170,392);await page.locator('#view').screenshot(path=str(OUT/'save-confirm.png'));await click(760,450);await stable();(OUT/'saved-native.json').write_text(json.dumps(await api('editor/export'),indent=2))
   live=(await api('scenario'))['scenario'];th=next(o for o in live['layout']['buildings'] if o['data']==1000001);assert (th['x'],th['y'])==(9,37),(th,await page.locator('#error').inner_text())
   for key in ('army','spells','heroes','attacker','defender'):assert live.get(key)==fixture.get(key),key
   checks.append('native_save_automatically_updates_current_layout_and_preserves_attack_defense_composition')
   saved_id=(await api('state'))['battle_id'];await click(435,666);await page.wait_for_function('state.editing');await move((13,35));await cancel()
   assert (await api('state'))['battle_id']==saved_id
   after=(await api('scenario'))['scenario'];assert after==live;checks.append('changed_draft_cancel_preserves_saved_configuration_without_restarting_battle')
   await click(1230,48);await page.wait_for_url('**/original.html',timeout=10000);assert (await api('scenario'))['scenario']==live;checks.append('native_close_returns_to_synchronized_current_battle')
   await page.wait_for_function('chosen && !busy && !creating');await page.click('#openLayout');await page.wait_for_url('**/editor.html?session=*',timeout=60000);await page.wait_for_function('frameMeta && inputToken && state.editing');await cancel()
   exported=(await api('editor/export'))['scenario'];th=next(o for o in exported['layout']['buildings'] if o['data']==1000001);assert (th['x'],th['y'])==(9,37);assert exported['army'][0]['count']==17;checks.append('reentry_uses_saved_layout_and_current_army')
   # A separate tab replacing the battle must not be overwritten by this editor.
   newer=deepcopy(live);newer['army'][0]['count']=19;await api('create',{'scenario':newer,'view_only':True})
   session=(await api('editor/state'))['battle_id'];rejected=await api('editor/sync',{'battle_id':session},accepted=False);assert '其他页面' in rejected.get('error',''),rejected
   assert (await api('scenario'))['scenario']['army'][0]['count']==19;checks.append('stale_editor_cannot_overwrite_a_newer_battle_configuration')
   assert not errors,errors
   await page.locator('#view').screenshot(path=str(OUT/'saved-and-reentered.png'))
   result={'passed':True,'checks':checks,'browser_errors':errors};(OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
  except Exception as exc:
   (OUT/'verification.json').write_text(json.dumps({'passed':False,'checks':checks,'error':str(exc),'browser_errors':errors},indent=2)+'\n')
   raise
  finally:
   await page.goto('about:blank')
   await api('create',{'scenario':backup,'view_only':True})
   s=await api('editor/create',{'scenario':backup});page=await browser.new_page(viewport={'width':1600,'height':1200});await page.goto(BASE+'/editor.html?session='+s['battle_id']);await page.wait_for_function('frameMeta && inputToken && state.editing');await cancel();await browser.close()
asyncio.run(main())
