"""Actual HTTP + Chromium import, persistence, native editor and battle handoff."""
import asyncio,json
from pathlib import Path
from playwright.async_api import async_playwright
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'android-runtime/layout-import-audit';BASE='http://127.0.0.1:8766'
async def run():
 checks=[];errors=[];assets=[]
 async with async_playwright() as p:
  b=await p.chromium.launch(args=['--no-sandbox']);context=await b.new_context(viewport={'width':1440,'height':1050});page=await context.new_page();page.on('pageerror',lambda e:errors.append(str(e)));page.on('response',lambda r:assets.append(r.url) if r.status>=400 and '/api/' not in r.url else None)
  async def api(path,data=None,ok=True):
   r=await context.request.get(BASE+'/api/'+path,timeout=180000) if data is None else await context.request.post(BASE+'/api/'+path,data=data,timeout=180000);v=await r.json();assert r.ok==ok,(path,r.status,v);return v
  source=(await api('configuration/saved'))['scenario'];main=(await api('scenario'))['scenario'];editor_backup=(await api('editor/export'))['scenario']
  async def record(text):checks.append(text);print('PASS',text,flush=True)
  async def ready():
   await page.evaluate('window.allowLeave=true');await page.goto(BASE+'/configuration.html#defenseCastle');await page.wait_for_function('report && !pending',timeout=120000)
  async def imported():await page.wait_for_function('document.querySelector("#layoutImportDialog").open && !document.querySelector("#confirmLayoutImport").disabled',timeout=30000)
  async def native_click(x,y):
   await page.locator('#view').scroll_into_view_if_needed();await page.wait_for_function('frameMeta && state && frameMeta.battle_id===state.battle_id && frameMeta.camera_revision===state.camera_revision')
   box=await page.locator('#view').bounding_box();await page.mouse.click(box['x']+x*box['width']/1280,box['y']+y*box['height']/720);await page.wait_for_timeout(500)
  async def cancel_editor():
   await page.wait_for_function('frameMeta && inputToken && state.editing',timeout=90000);await native_click(1170,451)
   if (await api('editor/state'))['editing']:await native_click(760,450)
   for _ in range(30):
    status=await api('editor/state')
    if not status['editing']:break
    await asyncio.sleep(.1)
   if status['editing']:
    await page.locator('#view').screenshot(path=str(OUT/'cancel-retry.png'))
    await native_click(1170,451)
    if (await api('editor/state'))['editing']:await native_click(760,450)
   await page.wait_for_function('state && !state.editing && !syncing',timeout=30000)
  try:
   await ready();th=await page.evaluate('report.townhall');await page.click('#importLayout');await imported()
   assert f'防守 {th} 本' in await page.locator('#layoutImportScope').inner_text();assert await page.locator('#layoutChoices option').count()>0
   assert (await api('configuration/saved'))['scenario']==source
   await page.screenshot(path=str(OUT/'import-desktop.png'));await page.click('#cancelLayoutImport');assert await page.evaluate('!draftDirty()')
   await record('catalog opens for current defender tier, preview works, cancel leaves configuration unchanged')
   # DOM edits must travel through import, even though not yet saved.
   await page.click('#tab-army');troop=page.locator('input[data-group=army]').first;count=int(await troop.input_value());await troop.fill(str(max(1,count-1)));before=await page.evaluate('selection()');await page.click('#importLayout');await imported();await page.click('#cancelLayoutImport');assert await troop.input_value()==str(max(1,count-1))
   await page.click('#importLayout');await imported();await page.click('#confirmLayoutImport');await page.wait_for_function('!pending && !document.querySelector("#layoutImportDialog").open');assert await page.evaluate('selection()')==before;assert await page.evaluate('!draftDirty()');assert (await api('configuration/saved'))['scenario']==await page.evaluate('scenario')
   await record('confirmed import immediately becomes saved defense while preserving army selections')
   expected=await page.evaluate('scenario');saved=await api('configuration/saved');assert saved['scenario']==expected
   await ready();assert await page.evaluate('scenario')==expected;await record('imported layout and unchanged selections persist through save and reload')
   await page.click('#importLayout');await imported();await page.fill('#layoutSearch','no_such_layout_xyz');assert await page.locator('#layoutChoices option').count()==0;assert await page.locator('#confirmLayoutImport').is_disabled();await page.fill('#layoutSearch','');assert await page.locator('#layoutChoices').input_value()==''
   await page.select_option('#layoutKind','preset');e=page.locator('#layoutChoices option').first;await page.select_option('#layoutChoices',await e.get_attribute('value'));await imported()
   for payload,needle in [(b'<html>oops</html>','JSON'),(json.dumps({'buildings':[{'data':1000001,'lvl':0,'x':3,'y':3}]}).encode(),'1 本')]:
    await page.locator('#layoutFile').set_input_files({'name':'bad.json','mimeType':'application/json','buffer':payload});await page.wait_for_function('document.querySelector("#layoutImportStatus").dataset.error==="true"');assert needle in await page.locator('#layoutImportStatus').inner_text();assert await page.locator('#confirmLayoutImport').is_disabled()
   await page.locator('#layoutFile').set_input_files({'name':'large.json','mimeType':'application/json','buffer':b' '*1500001});assert await page.locator('#confirmLayoutImport').is_disabled();assert '1.5 MB' in await page.locator('#layoutImportStatus').inner_text()
   await record('search/category, empty results, invalid JSON, wrong tier and oversized uploads handled')
   for payload in [expected['layout'],expected,{'scenario':expected}]:
    await page.locator('#layoutFile').set_input_files({'name':'layout.json','mimeType':'application/json','buffer':json.dumps(payload).encode()});await imported();assert '调整位置 0 个' in await page.locator('#layoutImportSummary').inner_text()
   await record('raw layout, exported full scenario and wrapped JSON all preview correctly')
   for width in [1440,820,390,320]:
    await page.set_viewport_size({'width':width,'height':900});assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth');assert await page.locator('#layoutImportDialog').evaluate('(e)=>e.scrollWidth<=e.clientWidth+1'),width
    if width==390:await page.screenshot(path=str(OUT/'import-mobile.png'))
   await page.set_viewport_size({'width':1440,'height':1050});await page.keyboard.press('Escape');assert not await page.locator('#layoutImportDialog').is_visible();await record('dialog fits desktop/tablet/320–390 px mobile and Escape cancels')
   # Failure and an in-flight response after close must leave the draft intact.
   prior=await page.evaluate('scenario')
   await page.route('**/api/layout-library/import',lambda route:route.fulfill(status=400,content_type='application/json',body='{"error":"测试导入失败"}'))
   await page.click('#importLayout');await page.wait_for_function('document.querySelector("#layoutImportStatus").dataset.error==="true"');assert await page.locator('#confirmLayoutImport').is_disabled();await page.click('#cancelLayoutImport');assert await page.evaluate('scenario')==prior;await page.unroute('**/api/layout-library/import')
   async def delayed(route):await asyncio.sleep(.8);await route.continue_()
   await page.route('**/api/layout-library/import',delayed);await page.click('#importLayout');await page.wait_for_timeout(150);await page.click('#closeLayoutImport');await page.wait_for_timeout(1100);assert await page.evaluate('scenario')==prior;assert not await page.locator('#layoutImportDialog').is_visible();await page.unroute('**/api/layout-library/import');await record('failed and late responses do not overwrite the draft')
   # A failed save preserves both persisted and unsaved values; a retry commits once.
   await page.click('#importLayout');await imported();prior=await page.evaluate('scenario');persisted=await api('configuration/saved')
   await page.route('**/api/configuration/save',lambda route:route.fulfill(status=500,content_type='application/json',body='{"error":"测试保存失败"}'))
   await page.click('#confirmLayoutImport');await page.wait_for_function('!pending && document.querySelector("#layoutImportStatus").dataset.error==="true"');assert await page.evaluate('scenario')==prior;assert (await api('configuration/saved'))==persisted;assert await page.locator('#layoutImportDialog').is_visible()
   await page.unroute('**/api/configuration/save');await page.click('#confirmLayoutImport');await page.wait_for_function('!pending && !draftDirty() && !document.querySelector("#layoutImportDialog").open');assert (await api('configuration/saved'))['scenario']==await page.evaluate('scenario');await record('failed save preserves current defense and inputs; retry commits the imported defense')
   # Use native layout and battle on TH6 while retaining attacker tier.
   await page.select_option('#townhall','6');await page.wait_for_function('!pending && report.townhall===6');await page.click('#importLayout');await imported();await page.click('#confirmLayoutImport');await page.wait_for_function('!pending && !draftDirty() && !document.querySelector("#layoutImportDialog").open');native_expected=await page.evaluate('scenario');assert native_expected['attacker']==expected['attacker']
   # Return must show the imported layout without asking for another Create click.
   await page.click('#backBattle');await page.wait_for_url('**/original.html');await page.wait_for_function('chosen && !creating && !busy && !sessionStorage.getItem("pendingDefenseConfiguration")',timeout=180000)
   actual=(await api('scenario'))['scenario']
   def positions(value):return {g:sorted((o['data'],o['x'],o['y'],o.get('lvl',0)) for o in value['layout'].get(g,[])) for g in ['buildings','traps','heroFlags']}
   assert positions(actual)==positions(native_expected);assert actual['army']==native_expected['army'];assert actual['attacker']==native_expected['attacker'];await page.wait_for_function('frameMeta && state && frameMeta.battle_id===state.battle_id',timeout=90000);await page.locator('#frame').screenshot(path=str(OUT/'return-imported-battle.png'));await record('return after import automatically loads exact saved defense positions and army without Create click')
   await ready()
   await page.click('#openEditor');await page.wait_for_url('**/editor.html?session=*',timeout=180000);await page.wait_for_function('frameMeta && inputToken && state.editing',timeout=90000);await page.click('#importLayoutLink');assert '保存或取消' in await page.locator('#error').inner_text();assert 'editor.html' in page.url;await cancel_editor();export=(await api('editor/export'))['scenario'];assert export['army']==native_expected['army'];assert next(o['lvl']+1 for o in export['layout']['buildings'] if o['data']==1000001)==6
   await page.locator('#view').screenshot(path=str(OUT/'native-imported-layout.png'));await record('import reaches original editor; native cancel/export preserve attack composition and defender tier')
   # Latest persisted config may include serializer fields; create it through the main UI.
   await page.goto(BASE+'/original.html');await page.wait_for_function('chosen && !creating && !busy',timeout=120000);await page.click('#create');await page.wait_for_function('!creating && !busy',timeout=180000);s=await api('state');assert s['townhall']==6;assert s['attacker_townhall']==native_expected['attacker']['town_hall_lvl']+1
   await api('advance',{'steps':2,'actions':[]})
   await page.locator('#frame').screenshot(path=str(OUT/'native-imported-battle.png'));await record('saved imported layout creates original battle with independent attacker tier')
   assert not errors,errors;assert not assets,assets
  finally:
   await page.evaluate('window.allowLeave=true');await page.goto('about:blank');saved=await api('configuration/saved');await api('configuration/save',{'scenario':source,'expected_revision':saved['revision']});await api('create',{'scenario':main,'view_only':True})
   e=await api('editor/create',{'scenario':editor_backup});await page.goto(BASE+'/editor.html?session='+e['battle_id']);await cancel_editor()
   # Restore saved config last; committing an old editor may update it by design.
   saved=await api('configuration/saved');await api('configuration/save',{'scenario':source,'expected_revision':saved['revision']});assert (await api('configuration/saved'))['scenario']==source;assert (await api('scenario'))['scenario']==main
   await b.close();(OUT/'browser.json').write_text(json.dumps({'passed':len(checks)==11 and not errors and not assets,'checks':checks,'browser_errors':errors,'failed_assets':assets,'restored':True},ensure_ascii=False,indent=2))
 print(len(checks),'browser flows passed',flush=True)
if __name__=='__main__':asyncio.run(run())
