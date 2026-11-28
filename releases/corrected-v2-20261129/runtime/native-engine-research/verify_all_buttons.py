"""Real browser / real Android button audit, against button_audit_server only."""
import asyncio
from copy import deepcopy
import json
import sys
import time
from playwright.async_api import async_playwright
from engine_runtime import ROOT

OUT = ROOT/'android-runtime/full-button-audit'
BASE = (OUT/'url.txt').read_text().strip()
assert not BASE.endswith(':8766'), 'Never run this audit against the user session'


async def run(suite):
    records=[]
    errors=[]
    async with async_playwright() as pw:
        browser=await pw.chromium.launch(args=['--no-sandbox'])
        context=await browser.new_context(viewport={'width':1600,'height':1200},accept_downloads=True)
        page=await context.new_page()
        page.on('pageerror',lambda e: errors.append(str(e)))
        page.set_default_timeout(20000)
        async def api(path,data=None):
            r=await context.request.get(BASE+'/'+path,timeout=180000) if data is None else await context.request.post(BASE+'/'+path,data=data,timeout=180000)
            value=await r.json()
            assert r.ok,value
            return value
        async def record(name,work):
            started=time.monotonic()
            try:
                detail=await work()
                value={'name':name,'passed':True,'detail':detail}
            except Exception as e:
                value={'name':name,'passed':False,'error':str(e)}
                try:await page.screenshot(path=str(OUT/(suite+'-failure-'+str(len(records))+'.png')),full_page=True)
                except Exception:pass
            value['seconds']=round(time.monotonic()-started,2)
            records.append(value)
            print(json.dumps(value,ensure_ascii=False),flush=True)
            (OUT/(suite+'.json')).write_text(json.dumps({'real_android':True,'base':BASE,'records':records,'browser_errors':errors},ensure_ascii=False,indent=2))
        async def cfg():
            await page.goto(BASE+'/configuration.html')
            await page.wait_for_function('report && !pending')
        async def clean():
            if await page.evaluate('draftDirty()'):
                await page.click('#discardComposition')
                await page.wait_for_function('!pending && !draftDirty()')
        async def save():
            await page.click('#saveConfiguration')
            await page.wait_for_function('!pending')
            assert '配置已保存' in await page.locator('#status').inner_text()
        async def editor_ready():
            await page.wait_for_function('state?.ready && frameMeta && inputToken && !syncing && !cameraBusy',timeout=60000)
            await page.locator('#view').scroll_into_view_if_needed()
        async def click(x,y):
            await page.wait_for_function('inputToken && frameMeta && frameMeta.battle_id===state.battle_id && frameMeta.camera_revision===state.camera_revision && !cameraBusy && !inputRecovering')
            await page.locator('#view').scroll_into_view_if_needed()
            box=await page.locator('#view').bounding_box()
            await page.mouse.click(box['x']+x*box['width']/1280,box['y']+y*box['height']/720)
            await page.wait_for_function('!sending && queue.length===0')
            await page.wait_for_timeout(400)
        async def probe():return await api('audit/editor')
        if suite=='configuration':
            await cfg()
            async def tabs():
                for tab in ['army','heroes','reinforcements','defense']:
                    await page.click('#tab-'+tab)
                    assert await page.locator('#panel-'+tab).is_visible()
                    assert await page.locator('#tab-'+tab).get_attribute('aria-selected')=='true'
                await page.focus('#tab-defense')
                for key,tab in [('Home','army'),('ArrowRight','heroes'),('End','defense'),('ArrowLeft','reinforcements')]:
                    await page.keyboard.press(key)
                    assert await page.locator('#tab-'+tab).get_attribute('aria-selected')=='true'
                return '4 tabs + Home/End/Left/Right'
            await record('configuration tabs and keyboard',tabs)
            async def quantities():
                n=0
                for tab in ['army','reinforcements','defense']:
                    await page.click('#tab-'+tab)
                    cards=page.locator('#panel-'+tab+' .quantity-control')
                    for i in range(await cards.count()):
                        card=cards.nth(i);inp=card.locator('input');before=int(await inp.input_value());maximum=int(await inp.get_attribute('max'))
                        minus,plus=card.locator('button').nth(0),card.locator('button').nth(1)
                        if before<maximum:
                            await plus.click();assert int(await inp.input_value())==before+1
                            await minus.click();assert int(await inp.input_value())==before
                        elif before>0:
                            await minus.click();assert int(await inp.input_value())==before-1
                            await plus.click();assert int(await inp.input_value())==before
                        else:assert await minus.is_disabled() and await plus.is_disabled()
                        n+=2
                await clean()
                return {'individual_quantity_buttons':n}
            await record('every rendered troop/spell/reinforcement +/-',quantities)
            async def filters():
                await page.click('#tab-army')
                for query in ['野蛮人','Barbarian']:
                    await page.fill('#unitSearch',query)
                    assert await page.locator('#panel-army .unit:visible').count()>=1
                await page.fill('#unitSearch','no-such-unit-xyz')
                assert await page.locator('#panel-army .unit:visible').count()==0
                await page.fill('#unitSearch','');await page.check('#selectedOnly')
                assert await page.locator('#panel-army .unit:visible:not(.selected)').count()==0
                await page.uncheck('#selectedOnly')
            await record('search, no results, selected-only checkbox',filters)
            async def heroes():
                count=0
                for tab,side in [('heroes','attacker'),('defense','defender')]:
                    await page.click('#tab-'+tab)
                    checks=page.locator(f'input[data-hero="{side}"]')
                    for i in range(await checks.count()):
                        inp=checks.nth(i);before=await inp.is_checked()
                        await inp.set_checked(not before);assert await inp.is_checked()!=before
                        await inp.set_checked(before);count+=1
                await page.click('#tab-heroes')
                equipment=page.locator('select[data-equipment]:enabled')
                selections=0
                for i in range(await equipment.count()):
                    inp=equipment.nth(i);old=await inp.input_value()
                    options=await inp.locator('option').evaluate_all('(xs)=>xs.map(x=>x.value)')
                    for value in options:
                        await inp.select_option(value);assert await inp.input_value()==value;selections+=1
                    await inp.select_option(old)
                await clean()
                return {'hero_checkboxes':count,'equipment_options':selections}
            await record('each hero checkbox and enabled equipment option',heroes)
            async def halls():
                for field in ['attackTownhall','townhall']:
                    for th in range(1,19):
                        await page.select_option('#'+field,str(th))
                        await page.wait_for_function('!pending')
                        assert await page.locator('#'+field).input_value()==str(th),(field,th,await page.locator('#status').inner_text())
                await clean()
                return 'all 18 attacker tiers and all 18 defender tiers'
            await record('both town hall selectors, all 36 values',halls)
            async def buildings():
                await page.click('#tab-defense')
                await page.locator('.building-tools').first.locator('summary').click()
                objects=await page.evaluate('report.objects')
                modes=aims=0
                for obj in objects:
                    if not obj.get('mode_field') and not obj.get('aim_step'):continue
                    await page.select_option('#object',str(obj['id']))
                    if obj.get('mode_field'):
                        before=await page.locator('#mode').input_value()
                        await page.select_option('#mode','false' if before=='true' else 'true')
                        await page.select_option('#mode',before);modes+=1
                    if obj.get('aim_step'):
                        before=await page.locator('#aim').input_value()
                        await page.fill('#aim',str((int(before)+obj['aim_step'])%360));await page.fill('#aim',before);aims+=1
                if await page.locator('#guardian').is_visible():
                    before=await page.locator('#guardian').input_value()
                    for value in await page.locator('#guardian option').evaluate_all('(xs)=>xs.map(x=>x.value)'):
                        await page.select_option('#guardian',value)
                    await page.select_option('#guardian',before)
                await clean()
                return {'mode_objects':modes,'rotatable_objects':aims}
            await record('building modes, rotations and guardian choices',buildings)
            async def randomize():
                await page.click('#tab-defense')
                details=page.locator('.building-tools').nth(1)
                if not await details.get_attribute('open'):await details.locator('summary').click()
                before=await page.evaluate('stable(scenario.layout)')
                await page.fill('#seed','-1');await page.click('#random')
                assert '随机种子' in await page.locator('#status').inner_text()
                await page.fill('#seed','123');await page.click('#random');await page.wait_for_function('!pending')
                assert await page.evaluate('stable(scenario.layout)')!=before
                await clean();assert await page.evaluate('stable(scenario.layout)')==before
            await record('randomize seed rejection, permutation and undo',randomize)
            async def guard():
                await page.click('#tab-army')
                inp=page.locator('input[aria-label="army Barbarian"]');old=await inp.input_value()
                await inp.fill(str(max(1,int(old)-1)))
                await page.click('#reload');assert await page.locator('#discardDialog').is_visible()
                await page.click('#keepDraft');assert await inp.input_value()!=old
                await page.click('#reload');await page.click('#confirmDiscard')
                await page.wait_for_function('!pending');assert await inp.input_value()==old
                await inp.fill(str(max(1,int(old)-1)));await page.click('#backBattle')
                await page.keyboard.press('Escape');assert not await page.locator('#discardDialog').is_visible()
                await clean()
            await record('reload, keep editing, discard, Escape and guarded return',guard)
            async def durable():
                before=await api('api/view-state')
                await page.click('#tab-army');inp=page.locator('input[aria-label="army Barbarian"]')
                old=int(await inp.input_value());await inp.fill(str(old-1 if old>1 else old+1));await save()
                after=await api('api/view-state')
                assert before['battle_id']==after['battle_id'] and before['frame']==after['frame']
                await page.reload();await page.wait_for_function('report && !pending')
                assert int(await inp.input_value())!=old
                async with page.expect_download() as download:await page.click('#download')
                path=await(await download.value).path();exported=json.loads(path.read_text())
                assert exported==(await api('api/configuration/saved'))['scenario']
                for width in [320,390,820,1600]:
                    await page.set_viewport_size({'width':width,'height':1200})
                    assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                await page.set_viewport_size({'width':1600,'height':1200})
                await page.locator('.diagnostics summary').click()
                assert await page.locator('#scenario').is_visible()
                return {'battle_preserved':True,'download_roundtrip':True,'widths':[320,390,820,1600]}
            await record('Save, reload, download, diagnostics, responsive widths',durable)
            async def open_cold():
                calls=[]
                page.on('request',lambda r:calls.append(r.url) if r.method=='POST' and r.url.endswith('/api/editor/create') else None)
                started=time.monotonic()
                await page.locator('#openEditor').evaluate('(b)=>{b.click();b.click();}')
                await page.wait_for_timeout(3500)
                progress=await page.locator('#status').inner_text()
                assert '已等待' in progress,progress
                await page.wait_for_url('**/editor.html?session=*',timeout=180000)
                await editor_ready()
                assert len(calls)==1,calls
                assert (await api('api/editor/state'))['editing']
                await page.screenshot(path=str(OUT/'cold-editor.png'),full_page=True)
                return {'progress_at_3_5_seconds':progress,'native_ready_seconds':round(time.monotonic()-started,2),'create_requests':len(calls)}
            await record('Edit layout cold start and rapid double click',open_cold)
        elif suite=='editor':
            s=await api('api/editor/state')
            if not s['editing']:
                saved=await api('api/configuration/saved')
                s=await api('api/editor/create',{'scenario':saved['scenario'],'expected_configuration_revision':saved['revision']})
            await page.goto(BASE+'/editor.html?session='+s['battle_id']);await editor_ready()
            async def camera():
                for button in ['zoomIn','zoomOut','fit']:
                    before=(await api('api/editor/state'))['camera_revision']
                    await page.click('#'+button);await editor_ready()
                    assert (await api('api/editor/state'))['camera_revision']>before
                calls=[]
                async def delayed(route):
                    calls.append(1);response=await route.fetch();await asyncio.sleep(.3);await route.fulfill(response=response)
                await page.route('**/api/editor/camera',delayed)
                await page.evaluate('()=>{for(let i=0;i<8;i++)document.getElementById("zoomIn").click()}')
                await editor_ready();assert len(calls)==1
                await page.unroute('**/api/editor/camera');await page.click('#fit');await editor_ready()
                return 'zoom +/-, fit and eight rapid clicks serialized'
            await record('editor camera toolbar',camera)
            async def modes():
                results=[]
                for name,y,key,expected in [('Walls',205,'view_mode',1),('Scout',263,'view_mode',2),('Photo',320,'photo',True),('MoveAll',150,'move_all',True)]:
                    await click(1170,y);v=await probe();assert v[key]==expected,(name,v[key])
                    await click(640,640) if name=='MoveAll' else await click(1170,y)
                    v=await probe();assert v['view_mode']==0 and not v['photo'] and not v['move_all'],name
                    results.append(name)
                return results
            await record('native Walls, Scout, Photo, Move All and returns',modes)
            async def selection():
                objects=await api('api/editor/objects')
                tested=[]
                for data in [1000000]:
                    o=next((o for o in objects if o['data']==data and min(o['bounds'][:2])>=0 and o['bounds'][2]<1000 and o['bounds'][3]<450),None)
                    if not o:continue
                    bounds=o['bounds']
                    for fraction in [.55,.7,.4]:
                        await click((bounds[0]+bounds[2])/2,bounds[1]+(bounds[3]-bounds[1])*fraction)
                        v=await api('api/editor/controls')
                        if v['selected']==data:break
                    assert v['selected']==data,(data,v)
                    tested.append({'selected':data,'contextual_buttons':v['buttons']})
                    await click(200,430)
                assert tested,'No unobscured cannon found in viewport'
                return tested
            await record('native building selection and contextual controls inventory',selection)
            async def cancel():
                saved=await api('api/configuration/saved');before=await api('api/view-state')
                await click(1170,93)
                removed=await probe();assert all(min(o['draft'])<0 for o in removed['objects']),{'placed_after_remove':sum(min(o['draft'])>=0 for o in removed['objects'])}
                await click(1170,451)
                if (await api('api/editor/state'))['editing']:await click(760,450)
                await page.wait_for_function('!state.editing && !syncing',timeout=60000)
                assert not await page.locator('#error').inner_text(),await page.locator('#error').inner_text()
                exported=(await api('api/editor/export'))['scenario']
                for group in ['buildings','traps','heroFlags']:
                    positions=lambda s:sorted((o['id'],o['x'],o['y']) for o in s['layout'][group])
                    assert positions(saved['scenario'])==positions(exported),group
                after=await api('api/view-state')
                assert before['battle_id']==after['battle_id'],'Cancel unexpectedly recreated the running battle'
                return 'Remove All changes drafts; Cancel restores every committed coordinate; active battle retained'
            await record('native Remove All + Cancel confirmation + persistence',cancel)
            async def slots():
                for name,x,y in [('slot2',630,380),('slot1',250,370),('copy',640,666),('copy-cancel',640,666)]:
                    await click(x,y);v=await probe();assert v['windows'],name
                await click(810,135)
                assert '战争阵型入口已暂停' in await page.locator('#error').inner_text()
                assert (await api('api/editor/state'))['ready']
                await click(450,135);await click(435,666)
                await page.wait_for_function('state.editing')
                return 'slot1/2, Copy/Cancel, War explicit capability error, Home, Edit Layout recovery'
            await record('native layout slots and dialog buttons',slots)
            async def save_native():
                before=await api('api/view-state')
                await click(1170,392)
                await click(760,450)
                await page.wait_for_function('!state.editing && !syncing',timeout=60000)
                assert not await page.locator('#error').inner_text(),await page.locator('#error').inner_text()
                after=await api('api/view-state');assert before['battle_id']==after['battle_id']
                async with page.expect_download() as download:await page.click('#export')
                exported=json.loads((await(await download.value).path()).read_text())
                assert exported['layout']['buildings']
                await page.click('#configure');await page.wait_for_url('**/configuration.html?source=editor*')
                await page.wait_for_function('report && !pending')
                assert not await page.evaluate('draftDirty()')
            await record('native Save + confirm, export and configure committed layout',save_native)
            async def warm():
                s=await api('api/editor/state')
                await page.goto(BASE+'/editor.html?session='+s['battle_id']);await editor_ready()
                start=time.monotonic();await page.click('#create')
                await page.wait_for_function('!creating && state.editing && inputToken',timeout=180000);await editor_ready()
                elapsed=round(time.monotonic()-start,2)
                await click(1170,451)
                if (await api('api/editor/state'))['editing']:await click(760,450)
                await page.wait_for_function('!state.editing && !syncing',timeout=60000)
                await page.click('#battle');await page.wait_for_url('**/original.html')
                return {'warm_create_seconds':elapsed,'return_battle':True}
            await record('editor reentry button, Cancel, return to battle',warm)
            async def close():
                await page.goto(BASE+'/editor.html');await editor_ready()
                await click(1230,48);await page.wait_for_url('**/original.html',timeout=30000)
                return 'native X closes dialog and returns to battle'
            await record('native editor close X',close)
        elif suite=='combat':
            from full_configuration import prepare
            from serve_original_battle import Battle
            source=(await api('api/configuration/saved'))['scenario']
            scenario=prepare(source,11,attacker_th=11,selection={
                'army':[{'data':4000013,'count':2},{'data':4000006,'count':3},{'data':4000000,'count':5}],
                'spells':[{'data':26000002,'count':1},{'data':26000001,'count':1},{'data':26000005,'count':1}],
                'heroes':[{'data':data,'count':1} for data in [28000000,28000001,28000002]],
                'attacker_reinforcements':[{'id':4000051,'cnt':1},{'id':4000000,'cnt':5}]})
            s=await api('api/configuration/saved')
            await api('api/configuration/save',{'scenario':scenario,'expected_revision':s['revision']})
            await page.goto(BASE+'/original.html')
            await page.wait_for_function('chosen && frameMeta && !cameraBusy',timeout=60000)
            async def create_battle():
                calls=[]
                async def count(route):calls.append(1);await route.continue_()
                await page.route('**/api/create',count)
                await page.locator('#create').evaluate('(b)=>{b.click();b.click()}')
                await page.wait_for_function('!creating && !busy && state.townhall===11',timeout=180000)
                await page.wait_for_function('frameMeta && !cameraBusy && nativeCommit===null')
                await page.unroute('**/api/create')
                assert len(calls)==1,calls
                assert (await api('api/scenario'))['scenario']==scenario
                await page.evaluate('manuallyPaused=true')
                return {'create_requests':len(calls),'saved_scenario_used':True}
            await record('Create battle consumes saved settings; rapid double click',create_battle)
            async def cclick(x,y):
                await page.locator('#frame').scroll_into_view_if_needed()
                point=await page.evaluate('([x,y])=>{const r=renderRect();return [r.left+x*r.width/1280,r.top+y*r.height/720]}',[x,y])
                await page.mouse.click(*point);await page.evaluate('nativeInputChain');await page.wait_for_timeout(180)
            async def card(data):
                v=await api('api/original-controls');c=next(c for c in v['cards'] if c['data']==data)
                a,b,c,d=c['bounds'];await cclick((a+c)/2,(b+d)/2)
            async def world(x,y):
                projection=(await api('api/projection'))['points']
                point=Battle.world_to_screen(projection,{'x':x,'y':y});await cclick(point['x'],point['y'])
            async def command(kind,data=None):
                value=await api('api/state');assert not value.get('error'),value.get('error')
                c=value['commands'][-1]
                assert c['command_type']==kind and c['result']==0,c
                if data is not None:assert c['data']==data,c
            async def deployment():
                await card(4000013);await world(1,24);await command(7885,4000013)
                await card(4000051);await world(1,24);await command(7885,4000051)
                await card(4000051);await command(7183)
                await api('api/advance',{'steps':120,'view_only':True})
                value=await api('api/state');assert sum(e['kind']==1 and e['data']==4000000 for e in value['frame']['entities'])==5
                hero_selections=[]
                for i,data in enumerate([28000000,28000001,28000002]):
                    await card(data)
                    hero_selections.append({'native':(await api('api/original-controls'))['selected'],'debug':await page.evaluate('selected')})
                    await world(1,12+i*5);await command(7641,data)
                await api('api/advance',{'steps':60,'view_only':True})
                for data in [28000000,28000001,28000002]:
                    await card(data);await command(7060,data)
                for data in [26000002,26000001,26000005]:
                    await card(data);await world(5,22);await command(7739,data)
                return {'troops':True,'siege_and_unload':True,'heroes_and_abilities':3,'spells':3,'selection_diagnostics':hero_selections}
            await record('native troop, siege, unload, three heroes/skills, three spells',deployment)
            async def stepping():
                await page.wait_for_timeout(800)
                step=(await api('api/view-state'))['frame']['step']
                await page.click('#step');await page.wait_for_function('(n)=>state.frame.step===n',arg=step+1)
                await page.click('#fast');await page.wait_for_function('(n)=>state.frame.step===n && !busy',arg=step+121)
                await page.click('#play');await page.wait_for_function('playing')
                await page.wait_for_timeout(700);await page.click('#play');await page.wait_for_function('!playing && !playPending')
                assert (await api('api/view-state'))['frame']['step']>step+121
            await record('single step, advance120, play and pause',stepping)
            async def view():
                before=await api('api/view-state')
                for button in ['zoomin','zoomout','fit']:
                    await page.click('#'+button)
                    await page.wait_for_function('!cameraBusy && !nativeCommit && frameMeta.camera_revision===state.camera_revision')
                await page.click('#fullscreen');await page.wait_for_function('document.fullscreenElement')
                await page.click('#fullscreen');await page.wait_for_function('!document.fullscreenElement')
                for key in ['Control+=','Control+-','r']:
                    await page.locator('#viewport').focus();await page.keyboard.press(key)
                    await page.wait_for_function('!cameraBusy && !nativeCommit')
                after=await api('api/view-state');assert before['frame']==after['frame']
                for width in [390,768,1600]:
                    await page.set_viewport_size({'width':width,'height':1200})
                    assert await page.evaluate('document.documentElement.scrollWidth<=innerWidth+2')
                await page.set_viewport_size({'width':1600,'height':1200})
                return 'zoom +/-, fit, Ctrl +/-, R, fullscreen enter/exit, 3 viewport widths; no combat mutation'
            await record('battle camera, fullscreen, keyboard, responsive widths',view)
            async def debug():
                await page.locator('#debugControls summary').click()
                for value in await page.locator('#debugUnit option').evaluate_all('(xs)=>xs.map(x=>x.value)'):
                    await page.select_option('#debugUnit',value)
                    assert await page.evaluate('selected')==int(value)
                await page.select_option('#debugUnit','4000000')
                await page.fill('#x','1');await page.fill('#y','25');await page.fill('#quantity','1')
                await page.click('#deploy');await page.wait_for_function('!busy')
                await command(7885,4000000)
                await page.select_option('#debugUnit','28000000')
                assert await page.locator('#ability').is_enabled()
                await page.click('#ability');await page.wait_for_function('!busy')
                before=len((await api('api/state'))['commands'])
                await page.fill('#x','99');await page.click('#deploy')
                assert '请输入有效坐标' in await page.locator('#status').inner_text()
                assert len((await api('api/state'))['commands'])==before
                await page.fill('#x','1')
            await record('debug coordinate deployment and hero ability controls',debug)
            async def end_battle():
                await page.click('#fit');await page.wait_for_function('!cameraBusy && !nativeCommit')
                before=await api('api/view-state')
                started=time.monotonic();await cclick(80,558)
                await page.wait_for_timeout(400)
                await page.screenshot(path=str(OUT/'end-confirmation.png'),full_page=True)
                # Cancel first, then reopen and confirm.
                await cclick(520,450)
                assert not (await api('api/view-state'))['frame']['ended']
                await cclick(80,558);await cclick(760,450)
                await page.wait_for_function('state.frame.ended',timeout=15000)
                await command(7075)
                ended=await api('api/view-state');await page.wait_for_timeout(1500)
                assert (await api('api/view-state'))['frame']==ended['frame']
                await page.screenshot(path=str(OUT/'end-result.png'),full_page=True)
                async with page.expect_download() as download:await page.click('#export')
                journal=json.loads((await(await download.value).path()).read_text())
                assert len(journal['frames'])==ended['frame']['step']+1
                return {'EndBattle_Cancel_Confirm':True,'elapsed_seconds':round(time.monotonic()-started,2),'journal_frames':len(journal['frames'])}
            await record('End Battle, cancel/confirm, result, full journal download',end_battle)
            async def links():
                for link,fragment in [('attackConfig','attackArmy'),('defenseConfig','defenseCastle')]:
                    await page.click('#'+link);await page.wait_for_function('report && !pending')
                    assert page.url.endswith('#'+fragment)
                    await page.click('#backBattle');await page.wait_for_function('chosen && frameMeta')
                await page.locator('summary',has_text='原版与当前边界').click()
                async with context.expect_page() as popup:await page.get_by_role('link',name='查看逐项覆盖报告').click()
                report_page=await popup.value;await report_page.wait_for_function('data && document.querySelectorAll("#rows tr").length')
                for value in ['','home_troop','super_troop','home_spell','home_hero','siege']:
                    await report_page.select_option('#kind',value);assert await report_page.locator('#rows tr').count()>0
                await report_page.select_option('#kind','');await report_page.fill('#search','Barbarian')
                assert await report_page.locator('#rows tr').count()>0
                await report_page.fill('#search','no-such-unit-xyz');assert await report_page.locator('#rows tr').count()==0
                response=await context.request.get(BASE+'/api/coverage');assert response.ok
                await report_page.close()
                await page.click('#openLayout');await page.wait_for_url('**/editor.html?session=*',timeout=180000)
                await editor_ready();assert (await api('api/editor/state'))['editing']
                return 'attack/defense config links, back, coverage popup/search/all categories/raw report, battle Edit Layout link'
            await record('all battle navigation links and coverage controls',links)
        elif suite=='combat_extras':
            from full_configuration import prepare
            from serve_original_battle import Battle
            saved=await api('api/configuration/saved')
            scenario=prepare(saved['scenario'],18,attacker_th=18,selection={
                'army':[{'data':data,'count':1} for data in [4000000,4000001,4000002,4000003,4000004,4000005,4000006,4000007,4000008,4000010,4000011,4000012,4000013]],
                'spells':[{'data':data,'count':1} for data in [26000001,26000002,26000003,26000005,26000009,26000010]],
                'heroes':[{'data':data,'count':1} for data in [28000000,28000001,28000002]],
                'attacker_reinforcements':[{'id':4000051,'cnt':1},{'id':4000000,'cnt':5}]})
            await api('api/create',{'scenario':scenario,'view_only':True})
            await page.goto(BASE+'/original.html');await page.wait_for_function('chosen && frameMeta && !cameraBusy && !nativeCommit',timeout=60000)
            await page.evaluate('manuallyPaused=true')
            async def point(x,y):return await page.evaluate('([x,y])=>{const r=renderRect();return [r.left+x*r.width/1280,r.top+y*r.height/720]}',[x,y])
            async def cclick(x,y):
                await page.locator('#frame').scroll_into_view_if_needed();await page.mouse.click(*(await point(x,y)));await page.evaluate('nativeInputChain');await page.wait_for_timeout(300)
            async def drag(dx):
                await page.locator('#frame').scroll_into_view_if_needed();a=await point(640,665);b=await point(640+dx,665)
                await page.mouse.move(*a);await page.mouse.down();await page.mouse.move(*b,steps=18);await page.mouse.up();await page.evaluate('nativeInputChain');await page.wait_for_timeout(350)
            async def strip():
                before=await api('api/original-controls');assert len([c for c in before['cards'] if c['data']])>15
                await drag(-500);after=await api('api/original-controls')
                assert before['cards'][0]['bounds']!=after['cards'][0]['bounds']
                assert not (await api('api/state'))['commands']
                return {'native_cards':len([c for c in after['cards'] if c['data']]),'horizontal_drag_changes_bounds':True,'no_deployment_from_drag':True}
            await record('native army strip horizontal drag with over 15 cards',strip)
            async def popup():
                for _ in range(5):
                    c=next(c for c in (await api('api/original-controls'))['cards'] if c['data']==4000051)
                    x=(c['bounds'][0]+c['bounds'][2])/2
                    if 200<x<900:break
                    await drag(max(-500,min(500,600-x)))
                a,b,cx,d=c['bounds'];assert 100<(a+cx)/2<1000,c
                await cclick((a+cx)/2,d-15)
                await page.screenshot(path=str(OUT/'siege-selection-popup.png'),full_page=True)
                await cclick(cx+55,b-88)
                assert any(c['data']==16000000 and c['kind']==4 for c in (await api('api/original-controls'))['cards'])
                projection=(await api('api/projection'))['points'];p=Battle.world_to_screen(projection,{'x':1,'y':24})
                await cclick(p['x'],p['y'])
                value=await api('api/state');assert value['commands'][-1]['command_type']==7853 and value['commands'][-1]['result']==0,value['commands']
                return 'native siege dropdown changes to Clan Castle; original command 7853 deploys reinforcements'
            await record('native siege dropdown and Clan Castle choice',popup)
            async def terminal():
                await api('api/advance',{'steps':120,'view_only':True})
                await cclick(80,558);await cclick(760,450)
                await page.wait_for_function('state.frame.ended');await page.wait_for_timeout(4000)
                before=await api('api/view-state');await cclick(640,620)
                assert '尚未接入账号主页' in await page.locator('#status').inner_text()
                assert (await api('api/view-state'))['frame']==before['frame']
                for button in ['play','step','fast','deploy','ability']:assert await page.locator('#'+button).is_disabled()
                await page.click('#nextConfiguration');await page.wait_for_function('report && !pending')
                return {'native_account_home':'unsupported with explicit feedback','configure_next_battle_link':True,'terminal_combat_buttons_disabled':True}
            await record('result Return Home capability boundary and Configure next battle',terminal)
        elif suite in ('editor_extras','editor_view'):
            from full_configuration import prepare
            saved=await api('api/configuration/saved')
            scenario=prepare(saved['scenario'],6,attacker_th=6)
            async def load():
                s=await api('api/editor/create',{'scenario':scenario})
                await page.goto(BASE+'/editor.html?session='+s['battle_id']);await editor_ready()
            await load()
            async def group_move():
                baseline=await probe();positions=lambda v:sorted((o['id'],o['draft']) for o in v['objects'])
                await click(1170,150);assert (await probe())['move_all']
                await click(588,70);rotated=await probe();assert positions(rotated)!=positions(baseline)
                await click(692,70);assert positions(await probe())==positions(baseline)
                moves=[]
                for name,x,y in [('southwest',250,570),('northeast',1030,150),('southeast',1030,570),('northwest',250,150)]:
                    before=await probe();await click(x,y);after=await probe()
                    assert (await api('api/editor/state'))['ready']
                    moves.append({'arrow':name,'changed':positions(before)!=positions(after)})
                assert any(v['changed'] for v in moves),moves
                await click(640,640);assert not (await probe())['move_all']
                await click(1170,451)
                if (await api('api/editor/state'))['editing']:await click(760,450)
                await page.wait_for_function('!state.editing && !syncing')
                after=(await api('api/editor/export'))['scenario']
                for group in ['buildings','traps','heroFlags']:
                    coords=lambda s:sorted((o['id'],o['x'],o['y']) for o in s['layout'][group])
                    assert coords(after)==coords(scenario)
                return {'rotate_left_right_restores':True,'arrows':moves,'check_and_cancel_restore':True}
            if suite=='editor_extras':await record('Move All: both rotations, all four arrows, check and Cancel',group_move)
            async def erase():
                await load()
                target=next(o for o in await api('api/editor/objects') if o['data']==1000000 and o['bounds'][0]>0 and o['bounds'][3]<450)
                await click(1170,40)
                bounds=target['bounds'];await click((bounds[0]+bounds[2])/2,bounds[1]+.7*(bounds[3]-bounds[1]))
                current=next(o for o in (await probe())['objects'] if o['id']==target['id'])
                assert min(current['draft'])<0,current
                await click(1170,40)
                await click(1170,451)
                if (await api('api/editor/state'))['editing']:await click(760,450)
                await page.wait_for_function('!state.editing && !syncing')
                restored=next(o for o in (await api('api/editor/export'))['scenario']['layout']['buildings'] if o['id']==target['id'])
                original=next(o for o in scenario['layout']['buildings'] if o['id']==target['id'])
                assert (restored['x'],restored['y'])==(original['x'],original['y'])
                return 'Erase toggle removes selected building; toggle off and Cancel restores the saved building'
            if suite=='editor_extras':await record('native Erase On/Off and restoration',erase)
            async def context_remove():
                await load()
                target=next(o for o in await api('api/editor/objects') if o['data']==1000000 and o['bounds'][0]>0 and o['bounds'][3]<450)
                bounds=target['bounds'];await click((bounds[0]+bounds[2])/2,bounds[1]+.7*(bounds[3]-bounds[1]))
                controls=await api('api/editor/controls');assert controls['selected']==1000000 and controls['visible']
                bounds=next(b for b in controls['buttons'] if b['visible'])['bounds']
                await click((bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2)
                assert min(next(o for o in (await probe())['objects'] if o['id']==target['id'])['draft'])<0
                await page.screenshot(path=str(OUT/'context-remove.png'),full_page=True)
                return 'native contextual Remove button changes the original draft placement'
            if suite=='editor_extras':await record('native contextual Remove button',context_remove)
            if suite=='editor_view':
                async def pan():
                    for _ in range(3):await page.click('#zoomIn');await editor_ready()
                    objects=await api('api/editor/objects')
                    x,y=next((x,y) for y in range(100,450,35) for x in range(100,950,35) if all(not(o['bounds'][0]-20<=x<=o['bounds'][2]+20 and o['bounds'][1]-20<=y<=o['bounds'][3]+20) for o in objects))
                    await click(x,y)
                    before=await api('api/editor/projection')
                    box=await page.locator('#view').bounding_box();px=box['x']+x*box['width']/1280;py=box['y']+y*box['height']/720
                    await page.mouse.move(px,py);await page.mouse.down();await page.wait_for_timeout(100);await page.mouse.move(px+80,py+25,steps=18);await page.mouse.up()
                    await page.wait_for_function('!sending && queue.length===0');await page.wait_for_timeout(600)
                    assert (await api('api/editor/projection'))['points']!=before['points']
                    await page.click('#fit');await editor_ready()
                    await page.locator('#view').dispatch_event('wheel',{'deltaY':-120,'bubbles':True,'cancelable':True})
                    await page.wait_for_timeout(200)
                    return 'dragging empty ground changes native projection; fit remains usable; wheel is ignored as documented'
                await record('native editor empty-ground camera drag',pan)
                async def panel():
                    from PIL import Image,ImageChops,ImageStat
                    await page.locator('#view').screenshot(path=str(OUT/'panel-open.png'))
                    await click(1035,236);await page.locator('#view').screenshot(path=str(OUT/'panel-closed.png'))
                    first=Image.open(OUT/'panel-open.png').convert('RGB');second=Image.open(OUT/'panel-closed.png').convert('RGB')
                    region=(int(first.width*.85),0,first.width,int(first.height*.7))
                    difference=sum(ImageStat.Stat(ImageChops.difference(first.crop(region),second.crop(region))).mean)/3
                    assert difference>15,difference
                    await click(1233,360);await page.locator('#view').screenshot(path=str(OUT/'panel-reopened.png'))
                    after=Image.open(OUT/'panel-reopened.png').convert('RGB')
                    restored=sum(ImageStat.Stat(ImageChops.difference(first.crop(region),after.crop(region))).mean)/3
                    assert restored<5,restored
                    return {'native_panel_closed_difference':round(difference,2),'reopened_difference':round(restored,2)}
                await record('native editor wrench panel collapse/reopen',panel)
        elif suite=='faults':
            await cfg()
            async def saves():
                data=await page.evaluate('[...document.querySelectorAll("input[data-group=army]")].find(x=>+x.value>3).dataset.data')
                selector=f'input[data-group="army"][data-data="{data}"]'
                inp=page.locator(selector);old=int(await inp.input_value())
                before=await api('api/configuration/saved')
                await inp.fill(str(old-1))
                await page.route('**/api/configuration/save',lambda r:r.fulfill(status=500,json={'error':'audit save failure'}))
                await page.click('#saveConfiguration');await page.wait_for_function('!pending')
                assert 'audit save failure' in await page.locator('#status').inner_text()
                assert int(await inp.input_value())==old-1 and await page.locator('#saveConfiguration').is_enabled()
                assert (await api('api/configuration/saved'))['revision']==before['revision']
                await page.unroute('**/api/configuration/save');calls=[]
                async def delayed(route):calls.append(1);await asyncio.sleep(.3);await route.continue_()
                await page.route('**/api/configuration/save',delayed)
                await page.locator('#saveConfiguration').evaluate('(b)=>{b.click();b.click()}')
                await page.wait_for_function('!pending');assert len(calls)==1
                await page.unroute('**/api/configuration/save')
                second=await context.new_page();await second.goto(BASE+'/configuration.html');await second.wait_for_function('report && !pending')
                await inp.fill(str(old-2));await save()
                await second.fill(selector,str(old-3));await second.click('#saveConfiguration');await second.wait_for_function('!pending')
                assert '其他页面保存' in await second.locator('#status').inner_text()
                assert next(o for o in (await api('api/configuration/saved'))['scenario']['army'] if o['data']==int(data))['count']==old-2
                await second.close()
                return 'failed save retains draft; double save sends once; stale tab rejects overwrite'
            await record('save HTTP failure, retry, double click, stale tab conflict',saves)
            async def open_failure():
                await page.route('**/api/editor/create',lambda r:r.fulfill(status=502,body='<html>proxy failed</html>',content_type='text/html'))
                await page.click('#openEditor');await page.wait_for_function('!pending && !openingEditor')
                assert await page.locator('#openEditor').is_enabled()
                assert '打开阵型编辑失败' in await page.locator('#status').inner_text()
                await page.unroute('**/api/editor/create')
                await page.click('#openEditor');await page.wait_for_url('**/editor.html?session=*',timeout=180000);await editor_ready()
                return 'proxy HTML failure clears busy state; real retry opens the editor'
            await record('editor open failure and real retry',open_failure)
            async def stale_save():
                s=await api('api/editor/state')
                saved=await api('api/configuration/saved');changed=deepcopy(saved['scenario']);changed['army'][0]['count']-=1
                await api('api/configuration/save',{'scenario':changed,'expected_revision':saved['revision']})
                await click(1170,451)
                if (await api('api/editor/state'))['editing']:await click(760,450)
                await page.wait_for_function('!state.editing && !syncing')
                assert '其他页面保存' in await page.locator('#error').inner_text()
                assert (await api('api/configuration/saved'))['scenario']==changed
                return 'stale native editor cannot overwrite a newer saved army'
            await record('stale editor save conflicts preserve the newer configuration',stale_save)
        else:raise ValueError(suite)
        print('FINISHED',suite,'passed',sum(r['passed'] for r in records),'of',len(records),'errors',errors,flush=True)
        await browser.close()


if __name__=='__main__':asyncio.run(run(sys.argv[1]))
