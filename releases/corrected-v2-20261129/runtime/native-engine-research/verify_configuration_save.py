"""Real browser + real validation/storage; a fake engine keeps live play intact."""
import asyncio
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import urllib.request

from playwright.async_api import async_playwright
from engine_runtime import ROOT
from saved_configuration import SavedConfiguration
import serve_original_battle as service


async def run():
    out=ROOT/'android-runtime/configuration-save-audit';out.mkdir(exist_ok=True)
    def live(path):
        with urllib.request.urlopen('http://127.0.0.1:8766/api/'+path,timeout=30) as response:
            return json.load(response)
    source=live('scenario')['scenario'];template=live('view-state')
    with urllib.request.urlopen('http://127.0.0.1:8766/api/frame.jpg',timeout=30) as response:
        jpeg=response.read()
    with tempfile.TemporaryDirectory(prefix='coc-save-') as folder:
        service.configurations=SavedConfiguration(Path(folder)/'configuration.json')
        service.configurations.save(source,0)
        b=service.battle;creates=[];b.env=SimpleNamespace(scenario=deepcopy(source));b.jpeg=jpeg
        state=deepcopy(template);state.update(battle_id='test-0',error=None,playing=False,camera_revision=0)
        state['frame']=dict(state['frame'],step=0,clock=0,ended=False)
        b.live_state=state;b.state=lambda **_:deepcopy(b.live_state)
        b.loading={'active':False,'stage':'ready','elapsed':0}
        def create(scenario):
            creates.append(deepcopy(scenario));b.env.scenario=deepcopy(scenario)
            st=deepcopy(b.live_state);st.update(battle_id='test-'+str(len(creates)),
                townhall=next(o['lvl']+1 for o in scenario['layout']['buildings'] if o['data']==1000001),
                attacker_townhall=scenario['attacker']['town_hall_lvl']+1)
            st['frame']['inventory']=[dict(data=o['data'],count=o['count'],level=o['level']) for group in ['army','spells','heroes'] for o in scenario.get(group,[])]
            b.live_state=st;return deepcopy(st)
        b.create=create
        b.camera=lambda _:dict(deepcopy(b.live_state),applied_transform={'scale':1,'dx':0,'dy':0})
        stopped=threading.Event()
        def frames():
            while not stopped.wait(.08):
                with b.changed:
                    if not b.live_state.get('battle_id'):continue
                    b.revision+=1;b.image_metadata={'battle_id':b.live_state['battle_id'],'step':0,'camera_revision':0,'created':time.time(),'revision':b.revision}
                    b.changed.notify_all()
        threading.Thread(target=frames,daemon=True).start()
        class Handler(service.Handler):
            def log_message(self,*_):pass
        server=service.ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,directory=str(ROOT/'visualization')))
        threading.Thread(target=server.serve_forever,daemon=True).start()
        base='http://127.0.0.1:'+str(server.server_port);checks=[];errors=[]
        try:
            async with async_playwright() as p:
                browser=await p.chromium.launch(args=['--no-sandbox'])
                context=await browser.new_context(viewport={'width':1500,'height':1100})
                await context.add_init_script('window.VideoDecoder=undefined')
                page=await context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
                async def ready(target=page):
                    await target.goto(base+'/configuration.html');await target.wait_for_function('report && !pending')
                async def save(target=page):
                    await target.click('#saveConfiguration');await target.wait_for_function('!pending')
                def read():return service.configurations.read()
                army='input[aria-label="army Barbarian"]'
                await ready()
                assert await page.get_by_role('button',name='保存配置',exact=True).count()==1
                for label in ['保存选配','应用到战场','更新本数档位','应用模式','应用朝向']:
                    assert await page.get_by_role('button',name=label,exact=True).count()==0,label
                assert await page.locator('#saveConfiguration').is_disabled()
                checks.append('one save action; no apply or intermediate save')
                before=deepcopy(b.live_state)
                await page.fill(army,'99');await save()
                assert '配置已保存' in await page.locator('#status').inner_text()
                assert read()['scenario']['army'][0]['count']==99
                assert not creates and b.live_state==before
                service.configurations=SavedConfiguration(Path(folder)/'configuration.json')
                await ready();assert await page.locator(army).input_value()=='99'
                checks.append('durable save survives reload/store restart without resetting live battle')
                old_state,old_env,old_loading=b.live_state,b.env,b.loading
                b.live_state={'frame':None,'error':None};b.env=None;b.loading={'active':True,'stage':'starting_android_process'}
                await ready();assert await page.locator(army).input_value()=='99'
                b.live_state,b.env,b.loading=old_state,old_env,old_loading
                await ready();checks.append('saved configuration opens while Android is still starting')
                for value in ['','-1','0.5','1000']:
                    await page.fill(army,value);assert await page.locator('#saveConfiguration').is_disabled(),value
                await page.fill(army,'98')
                await page.route('**/api/configuration/save',lambda route:route.fulfill(status=500,json={'error':'test save rejected'}))
                await save();assert await page.locator(army).input_value()=='98'
                assert await page.evaluate('draftDirty()') and await page.locator('#saveConfiguration').is_enabled()
                await page.unroute('**/api/configuration/save')
                calls=[]
                async def slow_save(route):
                    calls.append(route.request.post_data_json);await asyncio.sleep(.2);await route.continue_()
                await page.route('**/api/configuration/save',slow_save)
                await page.locator('#saveConfiguration').evaluate('(b)=>{b.click();b.click();}')
                await page.wait_for_function('!pending');assert len(calls)==1,calls
                await page.unroute('**/api/configuration/save')
                checks.append('invalid inputs blocked; failed save retains edits; double click saves once')
                second=await context.new_page();second.on('pageerror',lambda e:errors.append(str(e)));await ready(second)
                await page.fill(army,'97');await save()
                await second.fill(army,'96');await save(second)
                assert '其他页面保存' in await second.locator('#status').inner_text()
                assert await second.locator(army).input_value()=='96' and read()['scenario']['army'][0]['count']==97
                await second.close();checks.append('stale tab cannot overwrite a newer saved configuration')
                await page.select_option('#townhall','7');await page.wait_for_function('!pending && report.townhall===7')
                assert await page.locator(army).input_value()=='97'
                await save();await ready();assert await page.locator('#townhall').input_value()=='7'
                checks.append('town hall changes automatically; a single save includes both tiers and army')
                await page.select_option('#townhall','11');await page.wait_for_function('!pending && report.townhall===11')
                await save()
                await page.click('#tab-defense')
                available=await page.evaluate('report.objects.filter(o=>o.mode_field)')
                assert available
                obj=available[0];await page.locator('.building-tools').first.locator('summary').click()
                await page.select_option('#object',str(obj['id']))
                old=await page.locator('#mode').input_value();await page.select_option('#mode','false' if old=='true' else 'true')
                await save();stored=next(o for o in read()['scenario']['layout'][obj['group']] if o['id']==obj['id'])
                assert stored[obj['mode_field']]==(old!='true')
                checks.append('building modes use the same save button')
                await page.click('#tab-army');await page.fill(army,'96');await page.click('#discardComposition')
                await page.wait_for_function('!pending');assert await page.locator(army).input_value()=='97'
                checks.append('undo restores the last saved configuration')
                await page.fill(army,'96');attempts=[]
                async def lost(route):
                    attempts.append(1);response=await route.fetch();assert response.ok;await route.abort('failed')
                await page.route('**/api/configuration/save',lost)
                await save();assert len(attempts)==1 and read()['scenario']['army'][0]['count']==96
                await page.unroute('**/api/configuration/save');await ready()
                assert await page.locator(army).input_value()=='96'
                checks.append('lost save response is never replayed; reopening recovers actual saved data')
                for width in [320,390,820,1500]:
                    await page.set_viewport_size({'width':width,'height':1100})
                    assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
                await page.screenshot(path=str(out/'single-save.png'),full_page=True)
                checks.append('single save layout fits 320/390/820/1500px')
                saved=deepcopy(read()['scenario'])
                invalid=deepcopy(saved);invalid['army'][0]['count']=10000
                revision=read()['revision']
                rejected=await context.request.post(base+'/api/create',data={'scenario':invalid,'persist_configuration':True,'expected_configuration_revision':revision})
                assert not rejected.ok and not creates
                stale=await context.request.post(base+'/api/create',data={'scenario':saved,'persist_configuration':True,'expected_configuration_revision':revision-1})
                assert not stale.ok and not creates and read()['revision']==revision
                checks.append('invalid/stale saved battle requests reject before touching the engine')
                await page.goto(base+'/');await page.wait_for_function('chosen && frameMeta && !cameraBusy')
                assert await page.locator('#townhall').input_value()=='11'
                await page.click('#create');await page.wait_for_function('!creating && !busy')
                await page.wait_for_function('frameMeta && frameMeta.battle_id===state.battle_id')
                assert len(creates)==1 and creates[-1]==saved
                checks.append('next battle automatically uses the saved configuration')
                await ready();await page.fill(army,'95');opened=[]
                async def editor(route):
                    opened.append(route.request.post_data_json);await route.fulfill(json={'battle_id':'editor-test'})
                await page.route('**/api/editor/create',editor)
                await page.route('**/editor.html?session=*',lambda route:route.fulfill(body='Editor opened',content_type='text/html'))
                await page.click('#openEditor');await page.wait_for_url('**/editor.html?session=editor-test')
                assert read()['scenario']['army'][0]['count']==95
                assert opened[0]['scenario']==read()['scenario'] and opened[0]['expected_configuration_revision']==read()['revision']
                checks.append('edit layout saves current inputs automatically before opening')
                assert not errors,errors
                await browser.close()
            result={'passed':True,'engine':'fake engine; real HTTP/validation/atomic storage/browser', 'checks':checks,'browser_errors':errors}
            (out/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
            print(json.dumps(result,ensure_ascii=False),flush=True)
        finally:
            stopped.set();server.shutdown();server.server_close()


if __name__=='__main__':asyncio.run(run())
