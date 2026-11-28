"""Original editor camera, live selection and a nonblank current rendered frame."""
import asyncio,json,math
from engine_runtime import ROOT
from playwright.async_api import async_playwright
async def main():
 base='http://127.0.0.1:8766'
 async with async_playwright() as p:
  b=await p.chromium.launch(headless=True,args=['--no-sandbox']);page=await b.new_page(viewport={'width':1500,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  async def api(path,data=None):
   r=await page.request.get(base+'/api/editor/'+path) if data is None else await page.request.post(base+'/api/editor/'+path,data=data,timeout=150000)
   v=await r.json();assert r.ok,v;return v
  scenario=(await(await page.request.get(base+'/api/scenario')).json())['scenario'];await api('create',{'scenario':scenario})
  await page.goto(base+'/editor.html');await page.wait_for_function('frameMeta!==null && inputToken',timeout=30000)
  async def current():await page.wait_for_function('frameMeta.camera_revision===state.camera_revision && !sending && !cameraBusy',timeout=10000)
  await page.click('#fit');await current();before=await api('projection')
  obj=next(o for o in await api('objects') if o['data']==1000001)
  x=(obj['bounds'][0]+obj['bounds'][2])/2;y=(obj['bounds'][1]+obj['bounds'][3])/2+3
  box=await page.locator('#view').bounding_box();await page.mouse.click(box['x']+x*box['width']/1280,box['y']+y*box['height']/720)
  await page.wait_for_function('!sending');controls=await api('controls');assert controls['selected']==1000001,controls
  def span(v):
   a,c=v['points'][:2];return math.hypot(c['x']-a['x'],c['y']-a['y'])
  for _ in range(3):await page.click('#zoomIn');await current()
  zoomed=await api('projection');assert span(zoomed)<span(before)*.7,(before,zoomed)
  # Native pan is handled by the original world input, not an authored map transform.
  objects=await api('objects')
  candidates=[(x,y) for y in range(80,500,35) for x in range(70,950,35)
              if all(not(o['bounds'][0]-20<=x<=o['bounds'][2]+20 and o['bounds'][1]-20<=y<=o['bounds'][3]+20) for o in objects)]
  assert candidates,'No empty ground for camera gesture'
  nx,ny=candidates[0]
  box=await page.locator('#view').bounding_box();x=box['x']+nx*box['width']/1280;y=box['y']+ny*box['height']/720
  await page.mouse.click(x,y);await page.wait_for_timeout(500);zoomed=await api('projection')
  await page.screenshot(path=str(ROOT/'android-runtime/editor-camera-before-pan.png'),full_page=True)
  await page.mouse.move(x,y);await page.mouse.down();await page.wait_for_timeout(100);await page.mouse.move(x+80,y+25,steps=18);await page.mouse.up();await page.wait_for_timeout(600)
  await current();panned=await api('projection');print('PAN PROJECTIONS',zoomed,panned,flush=True);await page.screenshot(path=str(ROOT/'android-runtime/editor-camera-after-pan.png'),full_page=True);assert panned['points']!=zoomed['points']
  await page.click('#fit');await current()
  camera_posts=0
  async def slow_camera(route):
   nonlocal camera_posts
   camera_posts+=1;response=await route.fetch();await asyncio.sleep(.3);await route.fulfill(response=response)
  await page.route('**/api/editor/camera',slow_camera)
  await page.evaluate("()=>{for(let i=0;i<8;i++)document.getElementById('zoomIn').click()}")
  await current();assert camera_posts==1,camera_posts
  assert await page.evaluate('(()=>{const revision=state.camera_revision;show({...state,camera_revision:revision-1});return state.camera_revision===revision})()')
  await page.unroute('**/api/editor/camera',slow_camera)
  await page.click('#fit');await current()
  first=await api('projection')
  await page.locator('#view').dispatch_event('wheel',{'deltaY':-120,'bubbles':True,'cancelable':True})
  await page.wait_for_timeout(200);second=await api('projection');print('WHEEL PROJECTIONS',first,second,flush=True);assert abs(span(first)-span(second))<.001,(first,second)
  colors=await page.evaluate('()=>{const d=ctx.getImageData(0,0,1280,720).data,s=new Set();for(let i=0;i<d.length;i+=400)s.add(`${d[i]},${d[i+1]},${d[i+2]}`);return s.size}')
  assert colors>100,colors;assert not await page.locator('#error').inner_text();assert not errors,errors
  # A camera gesture must not silently relocate a selected building. Commit
  # through the original Save/confirmation and check every native coordinate.
  box=await page.locator('#view').bounding_box()
  async def click(x,y):
   await page.mouse.click(box['x']+x*box['width']/1280,box['y']+y*box['height']/720);await page.wait_for_timeout(250)
  await click(1170,392);await click(760,450)
  await page.wait_for_function('state?.ready && !state.editing',timeout=15000)
  exported=await api('export');offset=0 if scenario['layout'].get('exp_ver')==2 else 3
  checked=0
  for group in ('buildings','traps','heroFlags'):
   actual={o['id']:o for o in exported['scenario']['layout'][group]}
   for obj in scenario['layout'][group]:
    after=actual[obj['id']];assert (after['x'],after['y'])==(obj['x']+offset,obj['y']+offset),(obj,after);checked+=1
  await page.screenshot(path=str(ROOT/'android-runtime/editor-camera-current.png'),full_page=True)
  result={'passed':True,'native_townhall_selection':True,'zoom_changes_original_projection':True,'native_drag_pans_camera':True,'overlapping_camera_requests_prevented':True,'stale_state_response_rejected':True,'wheel_does_not_zoom_world':True,'current_frame_sample_colors':colors,'committed_coordinates_preserved':checked,'browser_errors':errors}
  (ROOT/'android-runtime/editor-camera-view-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);await b.close()
if __name__=='__main__':asyncio.run(main())
