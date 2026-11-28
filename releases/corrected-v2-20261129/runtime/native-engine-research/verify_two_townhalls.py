"""Independent town-hall catalogs, native scene handoff and browser selectors."""
import asyncio,json,sys
from copy import deepcopy
from pathlib import Path
from playwright.async_api import async_playwright
from full_configuration import prepare,hero_options,MAX_TOWNHALL,stock
from defense_configuration import inspect,edit
BASE='http://127.0.0.1:8766'
OUT=Path(__file__).resolve().parents[1]/'android-runtime/two-townhalls-audit'

def matrix(source):
 checks=[]
 for attack in range(1,MAX_TOWNHALL+1):
  for defense in range(1,MAX_TOWNHALL+1):
   s=prepare(source,defense,attacker_th=attack);r=inspect(s);assert not r['issues'],(attack,defense,r['issues'])
   assert s['attacker']['town_hall_lvl']==attack-1 and s['defender']['town_hall_lvl']==defense-1
   for side,th in [('attacker',attack),('defender',defense)]:assert {o['id']:o['cnt']+1 for o in s[side]['hero_upgrade']}=={h['data']:h['level'] for h in hero_options(th)}
   assert r['full_configuration']['attacker_townhall']==attack
   assert r['full_configuration']['defender_townhall']==defense
   checks.append({'attacker':attack,'defender':defense,'passed':True})
  print('catalog matrix attack',attack,'passed',flush=True)
 # Tampering with either side's maxima or defense stock must fail.
 s=prepare(source,6,attacker_th=11)
 for side in ['attacker','defender']:
  bad=deepcopy(s);bad[side]['hero_upgrade'][0]['cnt']+=1;assert inspect(bad)['issues'],side
 bad=deepcopy(s);bad['layout']['buildings'].append(dict(next(o for o in bad['layout']['buildings'] if o['data']==1000008),id=500099999));assert inspect(bad)['issues']
 # Changing only attack keeps the exact defense placement; changing only
 # defense keeps a valid custom attack composition and its own hero levels.
 s['army'][0]['count']=17
 a=prepare(s,6,attacker_th=12);assert [(o['id'],o['x'],o['y']) for g in ['buildings','traps','heroFlags'] for o in a['layout'][g]]==[(o['id'],o['x'],o['y']) for g in ['buildings','traps','heroFlags'] for o in s['layout'][g]]
 d=prepare(s,9,attacker_th=11);assert d['army']==s['army'] and d['heroes']==s['heroes'] and d['attacker']==s['attacker']
 (OUT/'matrix.json').write_text(json.dumps({'passed':True,'pairs':checks,'negative_checks':3,'one_side_preserves_other':True},indent=2))

async def browser(source):
 checks=[];errors=[]
 async with async_playwright() as p:
  b=await p.chromium.launch(args=['--no-sandbox']);page=await b.new_page(viewport={'width':1600,'height':1200});page.on('pageerror',lambda e:errors.append(str(e)))
  async def api(path,data=None):
   r=await page.request.get(BASE+'/api/'+path,timeout=180000) if data is None else await page.request.post(BASE+'/api/'+path,data=data,timeout=180000)
   v=await r.json();assert r.ok,(path,v);return v
  async def click(x,y):
   r=await page.locator('#view').bounding_box();await page.mouse.click(r['x']+x*r['width']/1280,r['y']+y*r['height']/720);await page.wait_for_timeout(400)
  try:
   await page.goto(BASE+'/original.html');await page.wait_for_function('chosen && !busy && !creating')
   assert await page.locator('#attackTownhall option').count()==MAX_TOWNHALL
   assert await page.locator('#townhall option').count()==MAX_TOWNHALL
   for attack,defense in [(11,6),(6,11)]:
    await page.select_option('#attackTownhall',str(attack));await page.select_option('#townhall',str(defense));await page.click('#create');await page.wait_for_function('!creating && !busy',timeout=120000)
    state=await api('state');s=(await api('scenario'))['scenario'];assert state['attacker_townhall']==attack and state['townhall']==defense,(state.get('error'),state['townhall'])
    assert s['attacker']['hero_upgrade']==prepare(source,defense,attacker_th=attack)['attacker']['hero_upgrade']
    native_inventory={i['data']:i for i in state['frame']['inventory']}
    for hero in s['heroes']:assert native_inventory[hero['data']]['level']==hero['level'],(attack,defense,hero,native_inventory)
    checks.append(f'native_battle_attack_{attack}_defense_{defense}')
    await page.click('#attackConfig');await page.wait_for_function('report && !pending');assert await page.locator('#attackTownhall').input_value()==str(attack);assert await page.locator('#townhall').input_value()==str(defense)
    assert await page.locator('#heroChoices input').count()==len(hero_options(attack));assert await page.locator('#defendingHeroes input').count()==len(hero_options(defense))
    await page.click('#tab-heroes')
    await page.locator('#heroChoices').screenshot(path=str(OUT/f'a{attack}-d{defense}-attack-heroes.png'))
    await page.click('#tab-defense')
    await page.locator('#defendingHeroes').screenshot(path=str(OUT/f'a{attack}-d{defense}-defense-heroes.png'))
    checks.append(f'separate_configuration_catalogs_{attack}_{defense}')
    await page.click('#tab-army');await page.locator('input[data-group=army]').first.dispatch_event('input')
    await page.click('#setComposition');await page.wait_for_function('!pending');assert '草稿已更新' in await page.locator('#status').inner_text(),await page.locator('#status').inner_text()
    checks.append(f'save_composition_with_independent_equipment_and_reinforcements_{attack}_{defense}')
    if (attack,defense)==(11,6):
     prior=await page.evaluate('scenario');await page.select_option('#attackTownhall','12');await page.click('#maximize');await page.wait_for_function('!pending && report.attacker_townhall===12');new=await page.evaluate('scenario');assert new['defender']==prior['defender'];assert new['layout']==prior['layout']
     await page.select_option('#attackTownhall','11');await page.click('#maximize');await page.wait_for_function('!pending && report.attacker_townhall===11');prior=await page.evaluate('scenario')
     await page.select_option('#townhall','7');await page.click('#maximize');await page.wait_for_function('!pending && report.townhall===7');new=await page.evaluate('scenario');assert new['army']==prior['army'] and new['attacker']==prior['attacker']
     checks.append('configuration_page_changes_each_townhall_independently')
    await page.evaluate('allowLeave=true');await page.goto(BASE+'/original.html');await page.wait_for_function('chosen && !busy && !creating');await page.click('#openLayout');await page.wait_for_url('**/editor.html?session=*',timeout=120000);await page.wait_for_function('frameMeta && inputToken && state.editing')
    e=await api('editor/state');assert e['townhall']==defense and e['attacker_townhall']==attack
    objects=await api('editor/objects');assert len([o for o in objects if o['kind']==0])==len(s['layout']['buildings'])
    await click(1170,451)
    if (await api('editor/state'))['editing']:await click(760,450)
    await page.wait_for_function('state && !state.editing && !syncing');native_export=await api('editor/export');assert native_export['native_avatar']['hero_upgrade']==s['defender']['hero_upgrade'];export=native_export['scenario'];assert export['attacker']['town_hall_lvl']==attack-1 and export['defender']['town_hall_lvl']==defense-1
    assert export['defender']['hero_upgrade']==s['defender']['hero_upgrade']
    await page.locator('#view').screenshot(path=str(OUT/f'a{attack}-d{defense}-layout.png'))
    checks.append(f'original_layout_matches_defense_{defense}_and_keeps_attack_{attack}')
    await click(1230,48);await page.wait_for_url('**/original.html',timeout=15000);await page.wait_for_function('chosen && !busy && !creating')
   assert not errors,errors
   (OUT/'browser.json').write_text(json.dumps({'passed':True,'checks':checks,'browser_errors':errors},indent=2));print('browser checks passed',checks,flush=True)
  finally:
   await page.goto('about:blank');await api('create',{'scenario':source,'view_only':True});e=await api('editor/create',{'scenario':source});await page.goto(BASE+'/editor.html?session='+e['battle_id']);await page.wait_for_function('frameMeta && inputToken && state.editing');await click(1170,451)
   if (await api('editor/state'))['editing']:await click(760,450)
   await page.wait_for_function('state && !state.editing && !syncing');await b.close()

if __name__=='__main__':
 OUT.mkdir(exist_ok=True);source=json.loads((OUT/'before-main.json').read_text())['scenario']
 if '--matrix-only' in sys.argv:matrix(source)
 elif '--browser-only' in sys.argv:asyncio.run(browser(source))
 else:matrix(source);asyncio.run(browser(source))
