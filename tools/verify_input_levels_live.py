"""Native readback, no-render input, browser save/create and policy schema checks."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'native-engine-research'))
from level_configuration import prepare
from tools.verify_input_levels import mixed_scenario
BASE='http://127.0.0.1:8766'
OUT=ROOT/'android-runtime/input-levels-audit'


def api(path,data=None):
    request=urllib.request.Request(BASE+'/api/'+path,data=None if data is None else json.dumps(data).encode(),
                                   headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request,timeout=180) as response:return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(path+': '+exc.read().decode()) from exc


def check_native(s):
    native=api('configuration/native'); state=api('state')
    for group in ('buildings','traps'):
        actual={o['id']:o for o in native['village'][group]}
        for obj in s['layout'][group]:
            assert obj['id'] in actual,(group,obj['id'])
            assert actual[obj['id']]['lvl']==obj['lvl'],(group,obj,actual[obj['id']])
    inventory={o['data']:o for o in state['frame']['inventory']}
    for group in ('army','spells','heroes'):
        for obj in s[group]:assert inventory[obj['data']]['level']==obj['level'],(group,obj)
    for side in ('attacker','defender'):
        actual={h['id']:h['cnt'] for h in native[side]['hero_upgrade']}
        for row in s[side].get('hero_upgrade',[]):assert actual[row['id']]==row['cnt'],(side,row)
        expected_pairs=s[side].get('character_item_upgrades',[])
        native_pairs=native[side].get('character_item_upgrades',[])
        actual_items={row['id']:row['cnt'] for row in native_pairs} if native_pairs and isinstance(native_pairs[0],dict) else dict(zip(native_pairs[::2],native_pairs[1::2]))
        for ident,level in zip(expected_pairs[::2],expected_pairs[1::2]):
            assert actual_items[ident]==level,(side,'equipment',ident,level,actual_items.get(ident))
        actual_units={o['id']:o['lvl'] for o in native[side].get('alliance_units',[])}
        for row in s[side].get('alliance_units',[]):
            if row['cnt']:assert actual_units[row['id']]==row['lvl'],(side,'reinforcement',row)
    for obj in s['layout']['buildings']:
        actual=next(o for o in native['village']['buildings'] if o['id']==obj['id'])
        for key in ('wp_lvl','minilvl'):
            if key in obj:assert actual.get(key,0)==obj[key],(obj['id'],key,obj[key],actual.get(key))
    native_guardians={g['m_pGuardian']:g['m_pGuardianUpgradeLevel']
                      for g in native['village'].get('guardian_manager',{}).get('m_pGuardians',[])}
    for row in s['layout'].get('guardian_manager',{}).get('m_pGuardians',[]):
        assert native_guardians[row['m_pGuardian']]==row['m_pGuardianUpgradeLevel']
    return {'buildings':len(s['layout']['buildings']),'traps':len(s['layout']['traps']),
            'inventory_types':len(inventory),'passed':True}


async def browser_checks():
    from playwright.async_api import async_playwright
    errors=[]
    async with async_playwright() as p:
        browser=await p.chromium.launch(args=['--no-sandbox'])
        page=await browser.new_page(viewport={'width':1440,'height':1050})
        page.on('pageerror',lambda e:errors.append(str(e)))
        await page.goto(BASE+'/configuration.html')
        await page.wait_for_function('report && !pending',timeout=120000)
        assert not await page.evaluate('localErrors.length'),await page.evaluate('localErrors')
        current=await page.evaluate('scenario')
        first=next(o for o in current['army'] if o['level']>1)
        level=first['level']-1
        await page.locator(f'input[data-level-group="army"][data-data="{first["data"]}"]').fill(str(level))
        await page.click('#saveConfiguration')
        await page.wait_for_function('!pending && !draftDirty()',timeout=30000)
        expected=await page.evaluate('scenario')
        assert next(o for o in expected['army'] if o['data']==first['data'])['level']==level
        for group in ('spells','heroes','layout','defender'):
            assert expected[group]==current[group],group
        await page.reload();await page.wait_for_function('report && !pending',timeout=120000)
        assert await page.locator(f'input[data-level-group="army"][data-data="{first["data"]}"]').input_value()==str(level)
        await page.click('#tab-defense')
        wall=next(o for o in expected['layout']['buildings'] if o['data']==1000010 and o['lvl']>0)
        await page.locator('details.building-tools').first.evaluate('(e)=>e.open=true')
        await page.select_option('#object',str(wall['id']))
        await page.fill('#buildingLevel',str(wall['lvl']))
        await page.click('#saveConfiguration');await page.wait_for_function('!pending && !draftDirty()',timeout=30000)
        expected=await page.evaluate('scenario')
        assert next(o for o in expected['layout']['buildings'] if o['id']==wall['id'])['lvl']==wall['lvl']-1
        for width in (1440,390,320):
            await page.set_viewport_size({'width':width,'height':1000})
            assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
        await page.set_viewport_size({'width':1440,'height':1050})
        await page.screenshot(path=str(OUT/'input-levels-form.png'),full_page=True)
        await page.click('#backBattle');await page.wait_for_url('**/original.html')
        await page.wait_for_function('chosen && !creating && !busy',timeout=120000)
        await page.click('#create');await page.wait_for_function('!creating && !busy',timeout=180000)
        assert api('scenario')['scenario']==expected
        check_native(expected)
        # Open the actual native editor; cancel leaves the mixed levels intact.
        await page.goto(BASE+'/configuration.html');await page.wait_for_function('report && !pending',timeout=120000)
        await page.click('#openEditor');await page.wait_for_url('**/editor.html?session=*',timeout=180000)
        await page.wait_for_function('frameMeta && inputToken && state.editing',timeout=120000)
        async def click(x,y):
            box=await page.locator('#view').bounding_box()
            await page.mouse.click(box['x']+x*box['width']/1280,box['y']+y*box['height']/720)
            await page.wait_for_timeout(600)
        await click(1170,451)
        if api('editor/state')['editing']:await click(760,450)
        await page.wait_for_function('state && !state.editing && !syncing',timeout=30000)
        exported=api('editor/export')['scenario']
        for group in ('buildings','traps'):
            actual={o['id']:o['lvl'] for o in exported['layout'][group]}
            assert actual=={o['id']:o['lvl'] for o in expected['layout'][group]},group
        assert exported['army']==expected['army']
        assert exported['configuration_policy']=='input-levels-v1'
        assert not errors,errors
        await browser.close()
    return {'passed':True,'changed_troop_level':level,'wall_level':wall['lvl'],
            'save_reload_create_preserve_levels':True,'native_editor_cancel_preserves_levels':True,
            'responsive_widths':[1440,390,320],'page_errors':errors}


def main():
    saved=api('configuration/saved');original=api('scenario')['scenario']
    deadline=time.monotonic()+120
    while original is None and time.monotonic()<deadline:
        time.sleep(1);original=api('scenario')['scenario']
    assert original is not None
    result={}
    try:
        mixed=mixed_scenario()
        api('create',{'scenario':mixed,'view_only':True})
        result['mixed_native']=check_native(mixed)
        print('PASS mixed troop/spell/hero/building/trap native levels',flush=True)
        structured=api('structured-input')
        assert structured['schema_version']=='coc-policy-input-v1'
        assert any(e['availability']['configured_level'] for e in structured['entities'])
        assert all(e['level'] is None for e in structured['entities'] if not e['initial_layout_entity'])
        (OUT/'structured-input-example.json').write_text(json.dumps(structured,ensure_ascii=False,indent=2)+'\n')
        result['structured_input']={'passed':True,'static_entities':len(structured['map']['static_entities']),
                                     'runtime_entities':len(structured['entities'])}
        raw=prepare(mixed,6)
        api('create',{'scenario':raw,'view_only':True});result['original_th6_native']=check_native(raw)
        assert raw['layout_source'] and len(raw['layout']['buildings'])==164
        print('PASS original TH6 counts and levels reach native loader unchanged',flush=True)
        api('create',{'scenario':saved['scenario'],'view_only':True})
        result['browser']=asyncio.run(browser_checks())
        print('PASS browser save/reload/create/editor round trip',flush=True)
    finally:
        latest=api('configuration/saved')
        api('configuration/save',{'scenario':saved['scenario'],'expected_revision':latest['revision']})
        api('create',{'scenario':original,'view_only':True})
        assert api('configuration/saved')['scenario']==saved['scenario']
        assert api('scenario')['scenario']==original
    result.update(passed=True,saved_configuration_restored=True,main_scenario_restored=True)
    (OUT/'live.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('PASS all live input-level checks, user configuration restored',flush=True)


if __name__=='__main__':main()
