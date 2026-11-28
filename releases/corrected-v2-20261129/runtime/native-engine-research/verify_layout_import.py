"""Exercise imported archive layouts against the existing pinned configuration checks."""
import json,time
from pathlib import Path
from copy import deepcopy
import layout_library as lib
from full_configuration import prepare
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'android-runtime/layout-import-audit'
source=json.loads((OUT/'before-saved.json').read_text())['scenario']
checks=[];entries=lib.entries();results=[];started=time.monotonic()
for th in range(1,19):
 current=prepare(source,th)
 for entry in lib.entries(th):
  try:
   value=lib.import_layout(current,entry_id=entry['id'])
   assert value['scenario']['army']==current['army']
   assert value['scenario']['spells']==current['spells']
   assert value['scenario']['heroes']==current['heroes']
   assert value['scenario']['attacker']==current['attacker']
   assert value['scenario']['defender']['alliance_units']==current['defender']['alliance_units']
   assert not value['constraints']['issues']
   results.append({'id':entry['id'],'townhall':th,'filename':entry['filename'],'passed':True,'summary':value['import_summary']})
  except Exception as e:
   results.append({'id':entry['id'],'townhall':th,'filename':entry['filename'],'passed':False,'error':str(e)})
 print('TH',th,'checked',sum(r['townhall']==th for r in results),'failures',sum(not r['passed'] and r['townhall']==th for r in results),flush=True)
for th in range(1,19):
 r=next(r for r in results if r['townhall']==th and r['filename']==f'townhall{th}.json');assert r['passed'],r
checks.append('all 18 townhall presets import and preserve attack composition and defender reinforcements')
current=prepare(source,6);entry=next(e for e in lib.entries(6) if e['filename']=='townhall6.json');good=lib.import_layout(current,entry_id=entry['id']);layout=good['scenario']['layout']
for wrapped in [layout,{'layout':layout},{'scenario':{'layout':layout}}]:
 v=lib.import_layout(current,value=wrapped);assert v['import_summary']['moved']==0 and v['import_summary']['added']==0
checks.append('raw layout, full scenario and saved/export wrapper JSON round trips without relocation')
old=deepcopy(layout);old['exp_ver']=1
for g in ['buildings','traps','heroFlags']:
 for o in old[g]:o['x']-=3;o['y']-=3
v=lib.import_layout(current,value=old);assert [(o['data'],o['x'],o['y']) for o in v['scenario']['layout']['buildings']]==[(o['data'],o['x'],o['y']) for o in good['scenario']['layout']['buildings']]
checks.append('legacy coordinate migration preserves world placement')
for bad in [None,{},[],{'buildings':[]},{'buildings':[{'data':1000001,'lvl':5,'x':True,'y':3}]},{'buildings':[{'data':1000001,'lvl':5,'x':3.5,'y':3}]}]:
 try:lib.import_layout(current,value=bad)
 except (ValueError,TypeError):pass
 else:raise AssertionError(bad)
try:lib.import_layout(current,entry_id=next(e for e in lib.entries(11) if e['filename']=='townhall11.json')['id'])
except ValueError as e:assert '11 本' in str(e)
else:raise AssertionError('mismatched TH accepted')
try:lib.read_entry('../../etc/passwd')
except ValueError:pass
else:raise AssertionError('unlisted path accepted')
checks.append('wrong townhall, malformed uploads and unlisted IDs rejected without mutating caller')
assert current==prepare(source,6)
report={'passed':all(r['passed'] for r in results),'checks':checks,'catalog_entries':len(entries),'compatible':sum(r['passed'] for r in results),'rejected':[r for r in results if not r['passed']],'results':results,'seconds':time.monotonic()-started}
(OUT/'backend.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print('DONE',report['compatible'],'/',len(entries),'compatible',report['seconds'],flush=True)
