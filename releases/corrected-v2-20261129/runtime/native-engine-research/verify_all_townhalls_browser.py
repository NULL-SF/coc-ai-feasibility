"""All pinned TH choices and TH18 army/spell/defense-CC native editor roundtrip."""
import asyncio,json
from collections import Counter
from engine_runtime import ROOT
from playwright.async_api import async_playwright
BASE='http://127.0.0.1:8766'

async def run():
 checks=[];errors=[]
 async with async_playwright() as p:
  b=await p.chromium.launch(headless=True,args=['--no-sandbox']);page=await b.new_page(viewport={'width':1500,'height':1100});page.on('pageerror',lambda e:errors.append(str(e)))
  await page.goto(BASE+'/configuration.html');await page.wait_for_function('report?.known_bounds_passed===true',timeout=180000)
  values=await page.locator('#townhall option').evaluate_all('(els)=>els.map(e=>+e.value)');assert values==list(range(1,19)),values
  for th in values:
   await page.select_option('#townhall',str(th));await page.click('#maximize');await page.wait_for_function('(th)=>!pending && report.townhall===th',arg=th,timeout=30000)
   assert await page.evaluate('scenario.configuration_policy')=='full-attack-defense-v1'
   checks.append(th)
  for group in ['army','spells','defender']:
   for el in await page.locator(f'input[data-group="{group}"]').all():await el.fill('0')
  for group,ident,count in [('army',4000000,25),('army',4000001,25),('army',4000051,1),('spells',26000000,2),('spells',26000002,1),('defender',4000001,20)]:
   await page.locator(f'input[data-group="{group}"][data-data="{ident}"]').fill(str(count))
  await page.select_option('#guardian','107000001')
  assert await page.locator('#apply').is_disabled()
  assert '法术 4/11' in await page.locator('#usage').inner_text()
  assert '防守援军 20/55' in await page.locator('#usage').inner_text()
  await page.click('#setComposition');await page.wait_for_function('!pending && scenario.defender.castle_used===20 && scenario.spells.length===2')
  expected=await page.evaluate('scenario')
  assert sum(o['count'] for o in expected['army'])==51
  await page.screenshot(path=str(ROOT/'android-runtime/all-townhalls-configuration.png'),full_page=True)
  for width in [390,768,1500]:
   await page.set_viewport_size({'width':width,'height':1100});await page.wait_for_timeout(100)
   assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth+2'),width
  await page.click('#apply');await page.wait_for_url(BASE+'/',timeout=180000)
  await page.wait_for_function('frameMeta!==null && state?.frame?.step===0',timeout=60000)
  assert await page.evaluate('chosen')==expected
  response=await page.request.get(BASE+'/api/configuration/native');assert response.ok;native=await response.json()
  assert next(o for o in native['village']['buildings'] if o['data']==1000001)['m_currentGuardians_0']==107000001
  assert all(g['m_pGuardianUpgradeLevel']==4 for g in native['village']['guardian_manager']['m_pGuardians'])
  assert native['defender']['alliance_units']==expected['defender']['alliance_units']
  state=await (await page.request.get(BASE+'/api/state')).json();inventory={o['data']:o for o in state['frame']['inventory']}
  for group in ['army','spells']:
   for obj in expected[group]:assert inventory[obj['data']]['count']==obj['count'] and inventory[obj['data']]['level']==obj['level']
  await page.screenshot(path=str(ROOT/'android-runtime/th18-native-full-battle.png'),full_page=True)
  await page.goto(BASE+'/configuration.html');await page.wait_for_function('report?.townhall===18 && !pending')
  await page.click('#openEditor');await page.wait_for_url('**/editor.html*',timeout=180000)
  await page.wait_for_function('state?.editing && frameMeta!==null && inputToken!==null',timeout=60000);await page.wait_for_timeout(1200)
  async def click(x,y):
   rect=await page.locator('#view').bounding_box();await page.mouse.click(rect['x']+x*rect['width']/1280,rect['y']+y*rect['height']/720);await page.wait_for_timeout(350)
  await click(1170,392);await click(760,450);await page.wait_for_function('state?.ready && !state.editing',timeout=30000)
  response=await page.request.get(BASE+'/api/editor/export');saved=await response.json();assert response.ok,saved
  exported=saved['scenario'];assert exported['configuration_policy']=='full-attack-defense-v1'
  for group in ['buildings','traps']:
   assert Counter((o['data'],o['lvl'],o.get('minilvl',-1),o.get('wp_lvl',0)) for o in exported['layout'][group])==Counter((o['data'],o['lvl'],o.get('minilvl',-1),o.get('wp_lvl',0)) for o in expected['layout'][group])
  assert exported['layout']['guardian_manager']==expected['layout']['guardian_manager']
  assert next(o for o in exported['layout']['buildings'] if o['data']==1000001)['m_currentGuardians_0']==107000001
  assert exported['defender']['alliance_units']==expected['defender']['alliance_units']
  assert exported['army']==expected['army'] and exported['spells']==expected['spells']
  await page.click('#configure');await page.wait_for_url('**/configuration.html?source=editor*');await page.wait_for_function('report?.townhall===18 && !pending')
  assert await page.evaluate('scenario.defender.castle_used')==20
  assert not errors,errors
  out={'passed':True,'townhall_choices_checked':checks,'th18_army_spells_native_exact':True,'th18_defender_cc_native_exact':True,'th18_native_editor_save_roundtrip':True,'mini_weapon_levels_preserved':True,'guardian_selection_max_level_preserved':True,'responsive_widths':[390,768,1500],'browser_errors':errors}
  (ROOT/'android-runtime/all-townhalls-browser-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True);await b.close()
if __name__=='__main__':asyncio.run(run())
