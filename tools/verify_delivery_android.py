"""Exercise restored Android renderer through browser deployment and native feedback."""
from pathlib import Path
import argparse,json,time,urllib.request,hashlib,io
from PIL import Image,ImageStat
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--url',default='http://127.0.0.1:8766');p.add_argument('--output',type=Path,default=ROOT/'runs/android-interaction-check');a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
 def api(name,data=None):
  request=urllib.request.Request(a.url+'/api/'+name,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
  return json.load(urllib.request.urlopen(request,timeout=180))
 def jpeg():return urllib.request.urlopen(a.url+'/api/frame.jpg',timeout=30).read()
 started=time.monotonic();before=api('state');assert before['frame'] and not before['error'] and before['original_controls']
 raw=jpeg();image=Image.open(io.BytesIO(raw));assert image.size==(1280,720) and max(ImageStat.Stat(image).stddev)>10
 (a.output/'native-before.jpg').write_bytes(raw)
 card=next(c for c in api('original-controls')['cards'] if c['data']==4000013 and c['count']>0)
 p0,q,r=api('projection')['points'];aa,bb=(q['x']-p0['x'])/1280,(q['y']-p0['y'])/1280;cc,dd=(r['x']-p0['x'])/720,(r['y']-p0['y'])/720;det=aa*dd-bb*cc;dx,dy=1-p0['x'],24-p0['y'];world=((dd*dx-cc*dy)/det,(aa*dy-bb*dx)/det)
 with sync_playwright() as browser_api:
  browser=browser_api.chromium.launch(headless=True);page=browser.new_page(viewport={'width':1600,'height':1150});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto(a.url+'/original.html',wait_until='domcontentloaded');page.wait_for_function("document.querySelector('#connection')?.dataset.ready==='true'",timeout=180000)
  def click_native(x,y):
   rect=page.evaluate('renderRect()');page.mouse.click(rect['left']+x*rect['width']/1280,rect['top']+y*rect['height']/720,delay=60)
  x1,y1,x2,y2=card['bounds'];click_native((x1+x2)/2,(y1+y2)/2);page.wait_for_timeout(700)
  click_native(*world)
  deadline=time.monotonic()+20;deployed=None
  while time.monotonic()<deadline:
   after=api('state');deployed=next((c for c in after['commands'] if c.get('data')==4000013 and c.get('result')==0),None)
   if deployed:break
   time.sleep(.2)
  assert deployed,'Browser deployment did not produce a successful native troop command'
  api('play',{'playing':False,'demo':False});page.wait_for_timeout(700);paused=api('state');assert not paused['playing']
  page.locator('#step').click();deadline=time.monotonic()+10
  while time.monotonic()<deadline:
   after=api('state')
   if after['frame']['step']>paused['frame']['step']:break
   time.sleep(.1)
  assert after['frame']['step']==paused['frame']['step']+1 and not after['error']
  page.screenshot(path=str(a.output/'browser-after-deployment.png'));assert not errors,errors
  browser.close()
 raw_after=jpeg();assert hashlib.sha256(raw).digest()!=hashlib.sha256(raw_after).digest();(a.output/'native-after.jpg').write_bytes(raw_after)
 result={'passed':True,'seconds':time.monotonic()-started,'native_frame_size':list(image.size),'browser_deploy_command':deployed,'paused':not paused['playing'],'single_step_before':paused['frame']['step'],'single_step_after':after['frame']['step'],'native_image_updated':True,'javascript_exceptions':errors,'scope':'Restored Android/KVM: real original GLES frame, browser troop-card/world clicks, native successful deployment feedback, pause and single-step; not exhaustive gameplay coverage'}
 (a.output/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
