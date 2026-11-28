"""Real Chromium regression for the army builder. Restores the user's scenario."""
import asyncio,json
from pathlib import Path
from playwright.async_api import async_playwright
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'android-runtime/configuration-ui-audit'
BASE='http://127.0.0.1:8766'

async def run():
 checks=[];errors=[];bad_assets=[]
 async with async_playwright() as p:
  browser=await p.chromium.launch(args=['--no-sandbox'])
  context=await browser.new_context(viewport={'width':1440,'height':1100},accept_downloads=True)
  page=await context.new_page()
  page.on('pageerror',lambda e:errors.append(str(e)))
  page.on('response',lambda r:bad_assets.append((r.status,r.url)) if r.status>=400 and '/api/' not in r.url else None)
  async def api(path,data=None,ok=True):
   r=await context.request.get(BASE+'/api/'+path,timeout=180000) if data is None else await context.request.post(BASE+'/api/'+path,data=data,timeout=180000)
   v=await r.json()
   assert r.ok==ok,(path,r.status,v)
   return v
  source=(await api('scenario'))['scenario'];editor_source=json.loads((OUT/'before-editor.json').read_text())['scenario']
  (OUT/'test-before-main.json').write_text(json.dumps({'scenario':source}))
  async def record(name):
   checks.append(name);print('PASS',name,flush=True)
  async def ready(url='configuration.html'):
   await page.evaluate('window.allowLeave=true')
   await page.goto(BASE+'/'+url);await page.wait_for_function('report && !pending',timeout=120000)
   assert await page.evaluate('localErrors.length===0'),await page.evaluate('localErrors')
  async def idle():await page.wait_for_function('!pending')
  async def native_click(x,y):
   box=await page.locator('#view').bounding_box()
   await page.mouse.click(box['x']+x*box['width']/1280,box['y']+y*box['height']/720)
   await page.wait_for_timeout(400)
  async def cancel_editor():
   await page.wait_for_function('frameMeta && inputToken && state.editing',timeout=60000)
   await native_click(1170,451)
   if (await api('editor/state'))['editing']:await native_click(760,450)
   await page.wait_for_function('state && !state.editing && !syncing',timeout=30000)
  army='input[aria-label="army Barbarian"]';archer='input[aria-label="army Archer"]'
  try:
   await ready()
   assert await page.locator('#attackTownhall option').count()==18
   assert await page.locator('#townhall option').count()==18
   assert await page.evaluate("getComputedStyle(document.querySelector('.builder')).display==='grid'")
   assert await page.evaluate('JSON.stringify(scenario)')==json.dumps(source,separators=(',',':'),ensure_ascii=False)
   await record('current scenario preserved; both 18-tier selectors; stylesheet served')
   for tab in ['heroes','reinforcements','defense','army']:
    await page.click('#tab-'+tab);assert await page.locator('#panel-'+tab).is_visible()
    assert await page.locator('[role="tabpanel"]:visible').count()==1
   await page.locator('#tab-army').focus();await page.keyboard.press('ArrowRight');assert await page.locator('#tab-heroes').get_attribute('aria-selected')=='true'
   await page.keyboard.press('End');assert await page.locator('#panel-defense').is_visible()
   await page.keyboard.press('Home')
   await page.fill('#unitSearch','Barbarian');assert await page.locator('#panel-army .unit:visible').count()==1
   await page.fill('#unitSearch','野蛮');assert await page.locator('#panel-army .unit:visible').count()==1
   await page.fill('#unitSearch','no_such_unit');assert await page.locator('#panel-army .no-results').is_visible()
   await page.fill('#unitSearch','');await page.check('#selectedOnly');assert await page.locator('#panel-army .unit:visible').count()==2
   await page.uncheck('#selectedOnly');await record('all tabs, keyboard navigation, Chinese/English search, selected filter')
   original=await page.locator(army).input_value()
   for value in ['', '-1','0.5','151']:
    await page.fill(army,value);assert await page.locator('#setComposition').is_disabled();assert await page.evaluate('localErrors.length>0')
   await page.fill(army,'101');assert await page.locator('.meter.over').count()==1
   assert await page.locator('#apply').is_disabled();assert await page.locator('#attackTownhall').is_disabled()
   await page.fill(army,'0');await page.fill(archer,'0');assert '至少选择' in await page.locator('#compositionStatus').inner_text()
   await page.click('#discardComposition');assert await page.locator(army).input_value()==original
   await page.get_by_role('button',name='减少 Barbarian',exact=True).click()
   assert await page.locator(army).input_value()==str(int(original)-1)
   await page.click('#tab-heroes');await page.click('#tab-army');assert await page.locator(army).input_value()==str(int(original)-1)
   await page.click('#reload');assert await page.locator('#discardDialog').is_visible();await page.click('#keepDraft');assert await page.locator(army).input_value()==str(int(original)-1)
   await page.click('#reload');await page.click('#confirmDiscard');await idle();assert await page.locator(army).input_value()==original
   await record('invalid/overcapacity/zero army blocked; stepper; tab retention; reload keep/discard')
   await page.select_option('#townhall','7');assert await page.locator('#apply').is_disabled();assert await page.locator(army).is_disabled()
   await page.click('#backBattle');assert await page.locator('#discardDialog').is_visible();await page.click('#keepDraft')
   await page.click('#reload');await page.click('#confirmDiscard');await idle();assert await page.locator('#townhall').input_value()=='6'
   await record('pending town hall blocks composition/apply; navigation guard covers hall changes')
   await page.fill(army,'99')
   await page.route('**/api/configuration/edit',lambda route:route.fulfill(status=400,content_type='application/json',body='{"error":"测试：拒绝配置"}'))
   await page.click('#setComposition');await idle();assert await page.locator(army).input_value()=='99';assert await page.evaluate('compositionDirty');assert '拒绝配置' in await page.locator('#status').inner_text()
   await page.unroute('**/api/configuration/edit');await record('failed save preserves unsaved inputs and re-enables retry')
   saves=[]
   async def capture(route):
    saves.append(route.request.post_data_json);await asyncio.sleep(.2);await route.continue_()
   await page.route('**/api/configuration/edit',capture)
   await page.locator('#setComposition').evaluate('(b)=>{b.click();b.click();}')
   await idle();assert len(saves)==1;assert not await page.evaluate('compositionDirty');assert await page.locator(army).input_value()=='99'
   await page.unroute('**/api/configuration/edit');assert (await api('scenario'))['scenario']==source
   await record('double save sends one request; draft save leaves live battle unchanged')
   async with page.expect_download() as download_info:await page.click('#download')
   download=await download_info.value;path=await download.path();export=json.loads(Path(path).read_text());assert export==await page.evaluate('scenario');assert download.suggested_filename=='attack6-defense6-full-configuration.json'
   await record('export contains saved canonical draft and both town halls')
   await ready('configuration.html?attacker_townhall=11&townhall=6#heroChoices')
   assert await page.locator('#panel-heroes').is_visible()
   heroes=page.locator('input[data-hero="attacker"]');assert await heroes.count()>await page.evaluate('report.full_configuration.hero_slots')
   for h in await heroes.all():await h.check()
   assert await page.locator('#setComposition').is_disabled()
   await page.click('#discardComposition')
   first=heroes.first;card=first.locator('..').locator('..');gear=card.locator('select[data-equipment]')
   await first.check();await gear.nth(1).select_option(await gear.nth(0).input_value());assert await page.locator('#setComposition').is_disabled()
   await first.uncheck();assert await gear.nth(0).is_disabled();assert await gear.nth(1).is_disabled();assert await page.evaluate('localErrors.length===0')
   await page.click('#setComposition');await idle();assert not await page.evaluate('compositionDirty'),await page.locator('#status').inner_text()
   await record('hero slot excess and duplicate gear blocked; unchecked hero gear omitted on save')
   await page.click('#tab-defense');defhero=page.locator('input[data-hero="defender"]:checked').first;await defhero.uncheck();assert await page.locator('#setComposition').is_disabled();await page.click('#discardComposition')
   await page.locator('input[aria-label="defender Archer"]').fill('21');assert await page.locator('.meter.over').count()==1;await page.click('#discardComposition')
   await page.click('#tab-reinforcements');await page.locator('input[aria-label="attacker Archer"]').fill('21');assert await page.evaluate('localErrors.length===0');await page.click('#discardComposition')
   await record('defender hero slots enforced; independent attack and defense reinforcement capacities')
   await page.select_option('#attackTownhall','12');await page.click('#maximize');await idle();assert await page.evaluate('report.attacker_townhall===12 && report.townhall===6')
   old_attack=await page.evaluate('JSON.stringify(scenario.attacker)');await page.select_option('#townhall','7');await page.click('#maximize');await idle();assert await page.evaluate('report.townhall===7');assert await page.evaluate('JSON.stringify(scenario.attacker)')==old_attack
   await record('independent town hall updates retain opposite-side configuration')
   # Explicit reload reads the actual battle, rather than reusing pinned old URL tiers.
   await page.click('#reload');await page.click('#confirmDiscard');await idle();assert await page.locator('#attackTownhall').input_value()=='6';assert await page.locator('#townhall').input_value()=='6'
   await record('reload recovers actual current tiers instead of stale URL tiers')
   for width in [1600,1280,820,390,320]:
    await page.set_viewport_size({'width':width,'height':1000})
    for tab in ['army','heroes','reinforcements','defense']:
     await page.click('#tab-'+tab)
     assert await page.evaluate('document.documentElement.scrollWidth <= innerWidth'),(width,tab)
     assert await page.locator('#apply').is_visible()
    if width in [1600,390]:
     await page.click('#tab-army');await page.screenshot(path=str(OUT/('desktop.png' if width==1600 else 'mobile.png')),full_page=True)
   await record('20 responsive combinations: 320/390/820/1280/1600 px across all four tabs')
   await page.set_viewport_size({'width':1440,'height':1100})
   # Exercise actual application and stale-page rejection against the original process.
   await page.click('#tab-army');await page.fill(army,'99');await page.click('#setComposition');await idle()
   saved=await page.evaluate('scenario');old_id=await page.evaluate('sourceBattleId')
   await page.click('#apply');await page.wait_for_url('**/original.html',timeout=120000)
   current=(await api('scenario'))['scenario'];assert current==saved
   await record('saved army applies to original native battle; API scenario matches exactly')
   for endpoint in ['create','editor/create']:
    result=await api(endpoint,{'scenario':source,'expected_battle_id':old_id},ok=False);assert '其他页面更新' in result['error'];assert (await api('scenario'))['scenario']==saved
   await record('stale battle and editor submissions rejected without replacing current scenario')
   await ready()
   await page.route('**/api/create',lambda route:route.fulfill(status=500,content_type='application/json',body='{"error":"测试：载入失败"}'))
   await page.click('#apply');await idle();assert '载入失败' in await page.locator('#status').inner_text();assert await page.locator('#apply').is_enabled();assert page.url.find('configuration.html')>=0
   await page.unroute('**/api/create');await record('failed apply retains page and draft; retry re-enabled')
   await page.click('#openEditor');await page.wait_for_url('**/editor.html?session=*',timeout=120000);await page.wait_for_function('frameMeta && inputToken && state.editing',timeout=60000)
   estate=await api('editor/state');assert estate['townhall']==6 and estate['attacker_townhall']==6
   await cancel_editor()
   assert (await api('editor/export'))['scenario']['army']==saved['army'];await record('saved composition reaches original layout editor with correct attack/defense tiers')
   await page.goto(BASE+'/configuration.html?townhall=bad');await page.wait_for_function('!pending');assert '无效' in await page.locator('#status').inner_text();assert await page.locator('#reload').is_enabled();await page.click('#reload');await page.wait_for_function('report && !pending')
   await record('invalid deep-link shows actionable error; reload recovers')
   for th in range(1,19):
    await ready(f'configuration.html?attacker_townhall={th}&townhall={th}')
    assert await page.evaluate(f'report.attacker_townhall==={th} && report.townhall==={th}')
    for tab in ['army','heroes','reinforcements','defense']:
     await page.click('#tab-'+tab)
     assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth')
   await record('all 18 town halls render valid army, heroes, reinforcements and defense panels')
   assert not errors,errors;assert not bad_assets,bad_assets
  finally:
   await page.evaluate('window.allowLeave=true');await page.goto('about:blank')
   await api('create',{'scenario':source,'view_only':True});e=await api('editor/create',{'scenario':editor_source});await page.goto(BASE+'/editor.html?session='+e['battle_id']);await cancel_editor()
   await api('create',{'scenario':source,'view_only':True})
   assert (await api('scenario'))['scenario']==source
   await browser.close()
   (OUT/'report.json').write_text(json.dumps({'passed':len(checks)==18 and not errors and not bad_assets,'checks':checks,'browser_errors':errors,'failed_assets':bad_assets,'restored_scenario':True},ensure_ascii=False,indent=2))
 print(len(checks),'checks passed',flush=True)

if __name__=='__main__':asyncio.run(run())
