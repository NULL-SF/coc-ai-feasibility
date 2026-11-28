"""User paths across battle/config/editor, stale sessions and failed navigation."""
import asyncio,json
from engine_runtime import ROOT
from playwright.async_api import async_playwright
BASE='http://127.0.0.1:8766'
async def run():
 checks=[];errors=[]
 async with async_playwright() as p:
  b=await p.chromium.launch(args=['--no-sandbox']);page=await b.new_page(viewport={'width':1500,'height':1100});page.on('pageerror',lambda e:errors.append(str(e)))
  async def api(path,data=None):
   r=await (page.request.get(BASE+'/api/'+path,timeout=180000) if data is None else page.request.post(BASE+'/api/'+path,data=data,timeout=180000));v=await r.json();assert r.ok,(path,v);return v
  await page.goto(BASE);await page.wait_for_function('chosen!==null && state?.townhall',timeout=180000)
  source=(await api('scenario'))['scenario']
  async def draft(th,count=None):return (await api('configuration/edit',{'scenario':source,'operation':{'op':'full_configuration','townhall':th,**({'selection':{'army':[{'data':4000000,'count':count}]}} if count else {})}}))['scenario']
  s12=await draft(12);await api('create',{'scenario':s12,'view_only':True});await api('editor/create',{'scenario':s12,'view_only':True})
  await page.goto(BASE);await page.wait_for_function('chosen!==null && frameMeta!==null');await page.select_option('#townhall','6');await page.click('#openLayout');await page.wait_for_url('**/editor.html?session=*',timeout=180000);await page.wait_for_function('state?.townhall===6 && frameMeta!==null && inputToken!==null',timeout=60000)
  assert '6 本' in await page.locator('#state').inner_text();assert (await api('scenario'))['scenario']['layout']['buildings']!=[]
  # Going to config before native Save must reject, not load the old TH12 battle.
  await page.click('#editorConfigLink');await page.wait_for_function('!pending');assert await page.evaluate('report===null');assert 'Save/Cancel' in await page.locator('#status').inner_text();assert await page.locator('#apply').is_disabled();await page.go_back();await page.wait_for_function('state?.townhall===6 && frameMeta!==null && inputToken!==null')
  async def native_click(x,y):
   r=await page.locator('#view').bounding_box();await page.mouse.click(r['x']+x*r['width']/1280,r['y']+y*r['height']/720);await page.wait_for_timeout(350)
  await native_click(1170,392);await native_click(760,450);await page.wait_for_function('state?.ready && !state.editing',timeout=30000)
  saved=(await api('editor/export'))['scenario'];assert next(o for o in saved['layout']['buildings'] if o['data']==1000001)['lvl']==5
  await page.click('#battle');await page.wait_for_url('**/original.html',timeout=180000);await page.wait_for_function('state?.townhall===6 && chosen!==null && frameMeta!==null',timeout=60000)
  n=await api('configuration/native');assert next(o for o in n['village']['buildings'] if o['data']==1000001)['lvl']==5
  checks.append('main selects 6 without Create; stale editor 12 replaced; native Save/export/battle all TH6')
  # Main config links carry selection even when live battle is another TH.
  await api('create',{'scenario':s12,'view_only':True});await page.goto(BASE);await page.wait_for_function('chosen!==null && state?.townhall===12');await page.select_option('#townhall','6');await page.click('#attackConfig');await page.wait_for_function('report?.townhall===6 && !pending');await page.click('#openEditor');await page.wait_for_url('**/editor.html?session=*',timeout=180000);await page.wait_for_function('state?.townhall===6 && inputToken!==null',timeout=60000)
  checks.append('selected 6 passed through configuration page into original editor while live battle stays 12')
  # A second tab replaces the session; the first must stop showing/using it.
  old_session=await page.evaluate('expectedSession');await api('editor/create',{'scenario':s12,'view_only':True});
  for endpoint in ['export','camera']:
   response=await (page.request.get(BASE+'/api/editor/export?battle_id='+old_session) if endpoint=='export' else page.request.post(BASE+'/api/editor/camera',data={'op':'fit','battle_id':old_session}));assert response.status==400;assert 'session changed' in (await response.json())['error']
  await page.wait_for_function('state?.ready===false && inputToken===null',timeout=10000);assert '其他页面' in await page.locator('#error').inner_text();await page.click('#create');await page.wait_for_function('state?.ready && state.townhall===12 && inputToken!==null',timeout=180000)
  checks.append('stale pinned editor detects external session change and explicit reload recovers')
  # A failed transfer stays on main and never falls back to the old editor.
  await page.goto(BASE);await page.wait_for_function('chosen!==null');await page.select_option('#townhall','6')
  async def reject(route):await route.fulfill(status=400,content_type='application/json',body='{"error":"handoff rejected"}')
  await page.route('**/api/editor/create',reject);await page.click('#openLayout');await page.wait_for_function('!busy');assert page.url==BASE+'/';assert 'handoff rejected' in await page.locator('#status').inner_text();assert await page.locator('#townhall').input_value()=='6';await page.unroute('**/api/editor/create',reject)
  checks.append('failed editor transfer keeps selected TH6 on main; no old-editor fallback')
  await page.route('**/api/create',reject);await page.click('#create');await page.wait_for_function('!creating && !busy');assert await page.locator('#townhall').input_value()=='6';assert await page.evaluate('state.townhall')==12;assert 'handoff rejected' in await page.locator('#status').inner_text();await page.unroute('**/api/create',reject)
  checks.append('failed battle create retains selected TH6 while clearly showing old live TH12')
  # Double-click only submits one native create.
  requests=[]
  async def count(route):requests.append(1);await asyncio.sleep(.2);await route.continue_()
  await page.route('**/api/editor/create',count);await page.dblclick('#openLayout');await page.wait_for_url('**/editor.html?session=*',timeout=180000);await page.wait_for_function('state?.townhall===6 && inputToken!==null',timeout=60000);assert len(requests)==1,requests;await page.unroute('**/api/editor/create',count)
  checks.append('double-click creates exactly one selected-TH6 editor')
  # Main tracks external battles and uses the latest composition, not old chosen.
  await page.goto(BASE);await page.wait_for_function('chosen!==null');external=await draft(12,37);await api('create',{'scenario':external,'view_only':True});await page.wait_for_function('state?.townhall===12');assert await page.locator('#townhall').input_value()=='12';await page.click('#create');await page.wait_for_function('!creating');assert (await api('scenario'))['scenario']['army'][0]['count']==37
  await page.select_option('#townhall','6');await api('create',{'scenario':await draft(18),'view_only':True});await page.wait_for_function('state?.townhall===18');assert await page.locator('#townhall').input_value()=='6';assert '18 本' in await page.locator('#loadedTownhall').inner_text()
  checks.append('external battle updates clean selection; explicit TH6 intent survives external TH18; create uses latest army')
  assert not errors,errors
  out={'passed':True,'checks':checks,'browser_errors':errors,'official_logic_modified':False};(ROOT/'android-runtime/handoff-audit/browser.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False),flush=True);await b.close()
if __name__=='__main__':asyncio.run(run())
