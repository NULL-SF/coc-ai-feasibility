"""Open the restored native editor in Chromium and verify its exported layout."""
from pathlib import Path
import argparse,json,time
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--url',default='http://127.0.0.1:8766');p.add_argument('--output',type=Path,default=ROOT/'runs/editor-delivery-check');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 with sync_playwright() as api:
  browser=api.chromium.launch(headless=True);page=browser.new_page(viewport={'width':1500,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  saved=page.request.get(a.url+'/api/configuration/saved').json()
  page.goto(a.url+'/editor.html',wait_until='domcontentloaded');page.locator('#create').click()
  page.wait_for_function('state?.ready && frameMeta!==null && inputToken',timeout=180000)
  state=page.request.get(a.url+'/api/editor/state').json();assert not state.get('error'),state
  # Native editor prohibits export while its draft is being edited. Cancel the
  # untouched draft using the real native controls, then export the saved layout.
  def click_native(x,y):
   rect=page.locator('#view').bounding_box();page.mouse.click(rect['x']+x*rect['width']/1280,rect['y']+y*rect['height']/720)
   page.wait_for_function('!sending && queue.length===0');page.wait_for_timeout(500)
  if state['editing']:
   click_native(1170,451)
   if page.request.get(a.url+'/api/editor/state').json()['editing']:click_native(760,450)
  page.wait_for_function('state?.ready && !state.editing',timeout=30000)
  exported=page.request.get(a.url+'/api/editor/export').json();assert 'scenario' in exported,exported
  counts={};shift=3 if saved['scenario']['layout'].get('exp_ver')!=2 and exported['scenario']['layout'].get('exp_ver')==2 else 0
  for group in ('buildings','traps','heroFlags'):
   old=saved['scenario']['layout'][group];new=exported['scenario']['layout'][group]
   assert sorted((x['id'],x['data'],x['x']+shift,x['y']+shift) for x in old)==sorted((x['id'],x['data'],x['x'],x['y']) for x in new),group
   counts[group]=len(new)
  page.locator('#fit').click();page.wait_for_function('!cameraBusy',timeout=30000);page.screenshot(path=str(a.output/'native-editor.png'))
  assert not errors,errors
  result={'passed':True,'seconds':time.monotonic()-start,'native_editor_ready':True,'browser_frame_received':True,'input_bound':True,'exported_layout_matches_saved':True,'layout_counts':counts,'native_legacy_coordinate_migration':shift,'native_cancel_clicked':True,'fit_camera_clicked':True,'javascript_exceptions':errors,'scope':'Restored Android original editor create, real browser frame, input binding, layout export identity and camera fit; no layout mutation'}
  (a.output/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False));browser.close()
if __name__=='__main__':main()
