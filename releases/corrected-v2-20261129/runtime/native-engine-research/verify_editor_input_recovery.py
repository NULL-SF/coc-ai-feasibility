"""Actual original editor pointers survive page loss and reject stale tabs."""
import argparse,asyncio,json
from engine_runtime import ROOT,OUT
from playwright.async_api import async_playwright

async def run(base):
 checks=[]
 async with async_playwright() as p:
  browser=await p.chromium.launch(headless=True,args=['--no-sandbox']);context=await browser.new_context(viewport={'width':1500,'height':1100});errors=[]
  async def open_page():
   page=await context.new_page();page.on('pageerror',lambda e:errors.append(str(e)));await page.goto(base+'/editor.html');await page.wait_for_function('state?.ready && inputToken && frameMeta!==null',timeout=60000);return page
  async def post(path,value,accepted=True):
   r=await context.request.post(base+'/api/editor/'+path,data=value,timeout=150000);v=await r.json()
   if accepted:assert r.ok,v
   return r,v
  await post('create',{'scenario':json.loads((OUT/'th11-original-controls.json').read_text())})
  first=await open_page();old=await first.evaluate('({battle_id:state.battle_id,input_token:inputToken,camera_revision:state.camera_revision})')
  def packet(binding,kinds):
   return {'input_token':binding['input_token'],'events':[dict(battle_id=binding['battle_id'],camera_revision=binding['camera_revision'],kind=k,x=100,y=100,id=0) for k in kinds]}
  await post('touch',packet(old,['down']))
  # Simulate tab death while its release packet is lost on the network.
  await first.route('**/api/editor/input/reset',lambda route:route.abort('failed'));await first.close()
  second=await open_page();current=await second.evaluate('({battle_id:state.battle_id,input_token:inputToken,camera_revision:state.camera_revision})')
  await post('touch',packet(current,['down']))
  r,v=await post('touch',packet(old,['up']),False);assert r.status==400
  _,v=await post('input/reset',dict(old,revoke=True));assert v['released'] is False
  await post('touch',packet(current,['up']));checks.append('new page releases abandoned native down; stale up/reset cannot cancel new gesture')
  bad=packet(current,['down','up']);bad['events'][1]['x']=-1
  r,_=await post('touch',bad,False);assert r.status==400
  await post('touch',packet(current,['down','up']))
  r,_=await post('touch',packet(current,['down','down']),False);assert r.status==400
  await post('touch',packet(current,['down','up']));checks.append('invalid coordinate or duplicate-down batch tail leaves no native down behind')
  # Drop the HTTP response only after the original down was actually applied.
  dropped=False
  async def lost_reply(route):
   nonlocal dropped
   if not dropped:
    dropped=True;await route.fetch();await route.abort('failed')
   else:await route.continue_()
  await second.route('**/api/editor/touch',lost_reply)
  box=await second.locator('#view').bounding_box();x,y=box['x']+box['width']*.15,box['y']+box['height']*.15
  await second.mouse.move(x,y);await second.mouse.down();await second.wait_for_function('!sending && !inputRecovering && inputToken && pointer===null',timeout=15000);await second.mouse.up()
  await second.unroute('**/api/editor/touch',lost_reply)
  await second.mouse.click(x,y);await second.wait_for_function('!sending && queue.length===0',timeout=10000)
  assert not await second.locator('#error').inner_text();checks.append('lost applied-down response resets native pointer without replaying gesture')
  # Old frames after a camera change must be closed without reaching drawImage.
  assert await second.evaluate("()=>{let closed=false;draw({close(){closed=true}},{battle_id:state.battle_id,camera_revision:state.camera_revision-1});return closed}")
  checks.append('stale camera frame discarded')
  # Save/cancel already produced a native LayoutsWindow in the separate editor
  # regression; full native edit-window reentry is tested there separately.
  assert not errors,errors
  result={'passed':True,'checks':checks,'browser_errors':errors,'native_input_rules_replaced':False}
  (ROOT/'android-runtime/editor-input-recovery-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);await browser.close()
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--base',default='http://127.0.0.1:8766');asyncio.run(run(parser.parse_args().base))
