"""Browser and read-only native checks for editor view removal/restoration.

Fixture mutations stay in the independent editor. Preserve the current saved
layout by default, or explicitly supply --restore-scenario after a runtime loss.
"""
import argparse,asyncio,json
from pathlib import Path
import frida
from PIL import Image,ImageChops,ImageStat
from engine_runtime import ROOT

BASE='http://127.0.0.1:8766'
OUT=ROOT/'android-runtime/editor-transition-audit'
PROBE=r'''
const b=Process.getModuleByName('libg.so').base;
const attach=new NativeFunction(Process.getModuleByName('liboffline_art_host.so').getExportByName('attach_component_thread'),'int',[]);
const bounds=new NativeFunction(b.add(0x10d8710),'void',['pointer','pointer','int']);
const findClip=new NativeFunction(b.add(0x10de240),'pointer',['pointer','pointer']);
const bgName=Memory.allocUtf8String('black_bg_fill');
rpc.exports={inspect(){attach();
 const h=b.add(0x194b618).readPointer(),owner=b.add(0x194b648).readPointer(),manager=b.add(0x194f2d0).readPointer();
 const objects=[],windows=[],slot=owner.add(0x30).readS32();
 for(const kind of [0,4,10])for(let a=manager.add(0x18+kind*24).readPointer();a.compare(manager.add(0x20+kind*24).readPointer())<0;a=a.add(8)){
  const v=a.readPointer(),o=v.add(8).readPointer(),c=o.add(0xa0).readPointer(),s=v.add(0x10).readPointer();
  const d=c.isNull()?ptr(0):c.add(0x18+slot*8).readPointer();
  objects.push({id:o.add(0x30).readS32(),kind,data:o.add(0x18).readPointer().add(24).readS32(),hidden:!!v.add(0x40).readU8(),visible:!s.isNull()&&!!s.add(8).readU8(),draft:d.isNull()?null:[d.readS32(),d.add(4).readS32()]});
 }
 for(let a=h.add(0x178).readPointer();a.compare(h.add(0x180).readPointer())<0;a=a.add(8)){
  const w=a.readPointer(),v=w.add(0x28).readPointer(),vt=w.readPointer().sub(b).toString();let backdrop=null;
  if(w.readPointer().equals(b.add(0x18493d0))){const p=findClip(v.add(0x90).readPointer(),bgName),r=Memory.alloc(16);bounds(p,r,1);backdrop=[0,4,8,12].map(o=>r.add(o).readFloat());}
  windows.push({vtable:vt,visible:!!v.add(8).readU8(),closing:!!w.add(0x24).readU8(),backdrop});
 }
 return {objects,windows,view_mode:owner.add(0x38).readS32(),photo:!!owner.add(0x2d).readU8(),move_all:!!owner.add(0x2e).readU8()};
}};
'''

async def main(restore_scenario=None):
 from playwright.async_api import async_playwright
 OUT.mkdir(exist_ok=True);records=[];errors=[];session=probe=None
 async with async_playwright() as pw:
  browser=await pw.chromium.launch(args=['--no-sandbox']);page=await browser.new_page(viewport={'width':1500,'height':1100})
  page.on('pageerror',lambda e:errors.append(str(e)))
  async def api(path,value=None):
   r=await page.request.get(BASE+'/api/editor/'+path,timeout=180000) if value is None else await page.request.post(BASE+'/api/editor/'+path,data=value,timeout=180000)
   v=await r.json();assert r.ok,v;return v
  if restore_scenario:
   v=json.loads(Path(restore_scenario).read_text());backup=v.get('scenario',v)
  else:backup=(await api('export'))['scenario']
  (OUT/'backup.json').write_text(json.dumps(backup,indent=2)+'\n')
  async def load():
   s=await api('create',{'scenario':backup});await page.goto(BASE+'/editor.html?session='+s['battle_id'])
   await page.wait_for_function('state?.ready && frameMeta!==null && inputToken',timeout=60000);await page.wait_for_timeout(500)
  async def click(x,y):
   r=await page.locator('#view').bounding_box();await page.mouse.click(r['x']+x*r['width']/1280,r['y']+y*r['height']/720)
   await page.wait_for_function('!sending && queue.length===0');await page.wait_for_timeout(450)
  async def capture(name):
   last=await page.evaluate('frameMeta.revision');await page.wait_for_function('(r)=>frameMeta.revision>r',arg=last)
   value=probe.exports_sync.inspect();await page.locator('#view').screenshot(path=str(OUT/(name+'.png')))
   records.append({'name':name,**value});return value
  def changed(a,c,region):
   first=Image.open(OUT/(a+'.png')).convert('RGB');second=Image.open(OUT/(c+'.png')).convert('RGB')
   box=tuple(int(v*s) for v,s in zip(region,(first.width,first.height,first.width,first.height)))
   return sum(ImageStat.Stat(ImageChops.difference(first.crop(box),second.crop(box))).mean)/3
  def restored(v):
   assert v['view_mode']==0 and not v['photo'] and not v['move_all'],v
   assert all(not o['hidden'] and o['visible'] for o in v['objects']),v
  def modal(v):
   assert v['windows'] and any(w['visible'] for w in v['windows']),v
   assert all(w['backdrop']==[0,0,1280,720] for w in v['windows'] if w['backdrop'] is not None),v
  try:
   await load()
   pid=json.loads((ROOT/'android-runtime/current-art-component.json').read_text())['pid']
   session=frida.get_device_manager().add_remote_device('127.0.0.1:27043').attach(pid);probe=session.create_script(PROBE);probe.load()
   baseline=await capture('baseline');restored(baseline)
   assert all(o['draft'] is not None and min(o['draft'])>=0 for o in baseline['objects']), 'Native initial layout command was not executed'
   for cycle in range(2):
    await click(1170,205);v=await capture(f'walls-{cycle}')
    assert v['view_mode']==1 and any(o['hidden'] for o in v['objects'] if o['kind']==0 and o['data']!=1000010)
    assert all(o['visible'] for o in v['objects'] if o['data']==1000010)
    assert changed('baseline',f'walls-{cycle}',(.4,.05,.82,.6))>3,'Native flags changed but browser retained previous buildings'
    await click(1170,205);restored(await capture(f'walls-return-{cycle}'))
    await click(1170,263);v=await capture(f'scout-{cycle}');assert v['view_mode']==2
    assert any(o['hidden'] for o in v['objects'] if o['kind']==4),'Scout mode did not hide traps'
    await click(1170,263);restored(await capture(f'scout-return-{cycle}'))
    await click(1170,320);v=await capture(f'photo-{cycle}');assert v['photo']
    assert changed('baseline',f'photo-{cycle}',(.84,.03,.99,.6))>15,'Photo retained side panel pixels'
    await click(1170,320);restored(await capture(f'photo-return-{cycle}'))
    await click(1170,150);v=await capture(f'move-all-{cycle}');assert v['move_all']
    await click(640,640);restored(await capture(f'move-all-return-{cycle}'))
   # Remove all really clears draft placements. Cancel restores every object.
   await click(1170,93);removed=await capture('remove-all')
   assert all(o['draft'] is not None and min(o['draft'])<0 for o in removed['objects']),'Remove all retained placed objects'
   if (await api('state'))['editing']:
    await click(1170,451)
    if (await api('state'))['editing']:await click(760,450)
   await page.wait_for_function('!state.editing');modal(await capture('layout-dialog'))
   saved=(await api('export'))['scenario']
   for group in ('buildings','traps','heroFlags'):
    positions=lambda s:sorted((o['id'],o['x'],o['y']) for o in s['layout'][group])
    assert positions(saved)==positions(backup),group
   for name,x,y in [('slot2',630,380),('slot1',250,370),('war',810,135),('home',450,135),('copy',640,666),('copy-cancel',640,666)]:
    await click(x,y);modal(await capture(name))
   await click(435,666);await page.wait_for_function('state.editing')
   v=await capture('dialog-to-world');assert not v['windows'];restored(v)
   assert changed('home','dialog-to-world',(.25,.0,.75,.12))>15,'Layout header pixels remained after returning'
   await click(1170,451)
   if (await api('state'))['editing']:await click(760,450)
   await page.wait_for_function('!state.editing');modal(await capture('final-dialog'))
   assert not errors,errors
   result={'passed':True,'transitions':len(records),'browser_errors':errors,'records':records,'official_client_equivalence_verified':False}
   (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'passed':True,'transitions':len(records),'browser_errors':errors}),flush=True)
  except Exception as e:
   (OUT/'verification.json').write_text(json.dumps({'passed':False,'error':str(e),'records':records},indent=2)+'\n');raise
  finally:
   if probe:probe.unload()
   if session:session.detach()
   await load();await click(1170,451)
   if (await api('state'))['editing']:await click(760,450)
   await browser.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--restore-scenario');asyncio.run(main(p.parse_args().restore_scenario))
