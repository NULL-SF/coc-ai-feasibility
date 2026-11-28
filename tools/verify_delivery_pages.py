"""Check shipped browser resources and initialization; optional live renderer acceptance."""
from pathlib import Path
import argparse,json
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--url',default='http://127.0.0.1:8766');p.add_argument('--require-native',action='store_true');p.add_argument('--output',type=Path,default=ROOT/'runs/browser-resource-check');a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True);report=[]
 with sync_playwright() as browser_api:
  browser=browser_api.chromium.launch(headless=True)
  for name in ('original.html','configuration.html','editor.html','ai-replays.html','unified-training.html'):
   page=browser.new_page(viewport={'width':1280,'height':900});errors=[];assets=[]
   page.on('pageerror',lambda e:errors.append(str(e)))
   page.on('response',lambda r:assets.append({'url':r.url,'status':r.status}) if '/api/' not in r.url else None)
   page.goto(a.url+'/'+name,wait_until='domcontentloaded');page.wait_for_timeout(1500)
   if a.require_native and name=='original.html':page.wait_for_function("document.querySelector('#connection')?.dataset.ready==='true'",timeout=180000)
   page.screenshot(path=str(a.output/(name+'.png')))
   report.append({'page':name,'static_failed':[x for x in assets if x['status']>=400],'javascript_exceptions':errors,'title':page.title()});page.close()
  browser.close()
 passed=not any(x['static_failed'] or x['javascript_exceptions'] for x in report)
 result={'passed':passed,'pages':report,'native_frame_required':a.require_native,'scope':'Static resource and JS initialization checks; first native frame additionally required only with --require-native'}
 (a.output/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False));assert passed,result
if __name__=='__main__':main()
