"""Check the live catalog, imports and browser preview without saving user data."""
import asyncio
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'native-engine-research'))
from full_configuration import prepare
import layout_library as lib

BASE = 'http://127.0.0.1:8766'


def api(path, data=None):
    payload = None if data is None else json.dumps(data).encode()
    request = urllib.request.Request(BASE+'/api/'+path, data=payload,
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


async def browser_preview():
    from playwright.async_api import async_playwright
    errors = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=['--no-sandbox'])
        page = await browser.new_page(viewport={'width': 1440, 'height': 1050})
        page.on('pageerror', lambda error: errors.append(str(error)))
        await page.goto(BASE+'/configuration.html')
        await page.wait_for_function('report && !pending', timeout=120000)
        await page.click('#importLayout')
        await page.wait_for_function('document.querySelector("#layoutImportDialog").open && '
                                     '!document.querySelector("#confirmLayoutImport").disabled', timeout=30000)
        count = await page.locator('#layoutChoices option').count()
        summary = await page.locator('#layoutImportSummary').inner_text()
        for text in ('补齐 0 个', '调整位置 0 个', '移除超额/旧对象 0 个', '更新等级 0 个'):
            assert text in summary, summary
        # Exercise a converted test/challenge/NPC layout as well as the preset.
        other = await page.locator('#layoutChoices option').evaluate_all(
            '(options)=>options.find(o=>!o.textContent.startsWith("[预设]"))?.value')
        if other:
            await page.select_option('#layoutChoices', other)
            await page.wait_for_function('!document.querySelector("#confirmLayoutImport").disabled', timeout=30000)
            other_summary = await page.locator('#layoutImportSummary').inner_text()
            for text in ('补齐 0 个', '调整位置 0 个', '更新等级 0 个'):
                assert text in other_summary, other_summary
        else:
            other_summary = None
        await page.click('#cancelLayoutImport')
        assert not await page.locator('#layoutImportDialog').is_visible()
        assert not errors, errors
        await browser.close()
    return {'passed': True, 'visible_entries': count, 'preset_summary': summary,
            'other_summary': other_summary, 'page_errors': errors}


def main():
    saved = api('configuration/saved')
    before_main = api('scenario')
    listed = api('layout-library')['entries']
    manifest = json.loads((lib.FULL_DEFENSE/'manifest.json').read_text())
    assert listed == manifest['entries'], 'HTTP catalog differs from the stored manifest'
    assert len(listed) == 638 and all(e['full_defense'] for e in listed)
    checked = []
    for th in range(1, 19):
        current = prepare(saved['scenario'], th)
        entry = next(e for e in listed if e['filename'] == f'townhall{th}.json')
        value = api('layout-library/import', {'scenario': current, 'entry_id': entry['id']})
        result = value['scenario']; summary = value['import_summary']
        assert not value['constraints']['issues']
        assert all(summary[k] == 0 for k in ('added', 'moved', 'omitted', 'levels_updated', 'modes_adjusted')), summary
        for key in ('army', 'spells', 'heroes', 'attacker', 'defender'):
            assert result[key] == current[key], (th, key)
        stored = json.loads((lib.FULL_DEFENSE/'layouts'/(entry['id']+'.json')).read_text())
        for group in ('buildings', 'traps'):
            # Hero Hall selection follows the user's defending hero lineup.
            # Its stock, levels and footprint still match the persisted file.
            def geometry(objects):
                return [{k: v for k, v in obj.items() if not k.startswith('attacking_hero')}
                        for obj in objects]
            assert geometry(result['layout'][group]) == geometry(stored['layout'][group]), (th, group)
        checked.append({'townhall': th, 'id': entry['id'], 'passed': True})
        print(f'Live HTTP full-defense import TH{th}: passed', flush=True)
    browser = asyncio.run(browser_preview())
    assert api('configuration/saved') == saved, 'Read-only checks changed saved configuration'
    assert api('scenario') == before_main, 'Read-only checks changed main scenario'
    report = {'passed': True, 'catalog_entries': len(listed), 'http_imports': checked,
              'browser': browser, 'saved_configuration_unchanged': True, 'main_scenario_unchanged': True}
    path = ROOT/'android-runtime/full-defense-dataset-audit/live-library.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print('PASS: live library, 18 town halls, browser preview and preserved user data', flush=True)


if __name__ == '__main__':
    main()
