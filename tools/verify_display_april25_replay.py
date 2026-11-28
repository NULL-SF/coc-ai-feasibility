"""Replay the exact failed visual battle at real-time speed through completion."""
import json,time,urllib.request
from pathlib import Path
OUT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors/display-crash-april25')
def api(path,data=None):
 req=urllib.request.Request('http://127.0.0.1:8766/api/'+path,data=None if data is None else json.dumps(data).encode(),headers={} if data is None else {'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req,timeout=150 if path=='create' else 20))
def main():
 source=json.loads((OUT/'scenario.json').read_text())['scenario'];started=time.monotonic()
 while api('progress').get('active'):
  assert time.monotonic()-started<150,'Initial display did not become ready';time.sleep(2)
 current=api('view-state')
 if current.get('scenario_id')!=source['id'] or current.get('error'):
  current=api('create',dict(scenario=source,view_only=True,expected_battle_id=current.get('battle_id')))
 assert not current.get('error'),current.get('error')
 ident=current['battle_id']
 if not current.get('playing') and not current['frame']['ended']:api('play',dict(playing=True,demo=True))
 rows=[];crossed=False
 while True:
  s=api('view-state');assert s['battle_id']==ident,'Display scene changed during audit';assert not s.get('error'),s.get('error')
  f=s['frame'];rows.append(dict(elapsed=time.monotonic()-started,step=f['step'],destruction=f['destruction'],ended=f['ended'],image_step=s.get('image_step')))
  crossed=crossed or f['step']>4199
  report=dict(state='verifying',scenario=source['id'],passed_failure_tick=crossed,latest=rows[-1],samples=rows)
  (OUT/'verification-progress.json').write_text(json.dumps(report,indent=2))
  if f['ended']:
   report.update(state='complete',passed=crossed,commands=len(s['commands']),rejected_commands=sum(c.get('result')!=0 for c in s['commands']),compute=s['compute'],final=f)
   assert crossed and report['rejected_commands']==0,report
   (OUT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('samples','compute')},ensure_ascii=False),flush=True);return
  assert time.monotonic()-started<320,'Display did not finish within realtime audit budget'
  if not rows[:-1] or rows[-1]['step']//1000!=rows[-2]['step']//1000:print('step',f['step'],'damage',f['destruction'],'crossed',crossed,flush=True)
  time.sleep(2)
if __name__=='__main__':main()
