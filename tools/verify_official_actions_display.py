"""Resident original renderer and native HUD synchronization for v3 actions."""
import json,urllib.request,urllib.error
from pathlib import Path
B='http://127.0.0.1:8766/api/';OUT=Path('runs/official-actions-v3-20261123');rows=[]
def api(p,d=None):
 r=urllib.request.Request(B+p,data=None if d is None else json.dumps(d).encode(),headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(r,timeout=150))
def advance(actions,steps=1):return api('advance',dict(steps=steps,actions=actions,view_only=True))
def reject(a):
 try:advance([a])
 except urllib.error.HTTPError as e:
  assert e.code==400;return json.loads(e.read())
 raise AssertionError('Masked command accepted')
def save(n):
 d=dict(state=api('state'),native=api('configuration/native'),controls=api('original-controls'))
 (OUT/(n+'.json')).write_text(json.dumps(d,indent=2));(OUT/(n+'.jpg')).write_bytes(urllib.request.urlopen(B+'frame.jpg').read());return d

def main():
 s=json.load(open('native-engine-research/international-18.647.5/th11-original-controls.json'));s['actions']=[]
 for first in ('siege','reinforcement'):
  api('create',dict(scenario=s,view_only=True));advance([],8)
  a=dict(kind=first,data=4000051 if first=='siege' else 16000000,x=1,y=24)
  if first=='siege':a.update(source='donated',slot=0)
  advance([a]);d=save('display-'+first)
  castle=[c for c in d['controls']['cards'] if c['data'] in (4000051,16000000)]
  assert len(castle)==1 and castle[0]['count']==0,castle
  assert castle[0]['data']==a['data'],castle
  error=reject(dict(kind='reinforcement' if first=='siege' else 'siege',data=16000000 if first=='siege' else 4000051,source='donated',x=1,y=24))
  if first=='siege':advance([dict(kind='unload',data=4000051)])
  advance([],120);save('display-'+first+'-released');rows.append(dict(first=first,card=castle[0],rejection=error,passed=True))
 api('create',dict(scenario=s,view_only=True));advance([],8)
 advance([dict(kind='hero_mode',data=28000002,mode=1)]);d=save('display-mode-preparation')
 assert d['native']['attacker']['hero_modes']==[dict(id=28000002,cnt=1)]
 advance([dict(kind='troop',data=4000013,x=1,y=24)]);advance([],120)
 advance([dict(kind='hero_mode',data=28000002,mode=0)]);d=save('display-mode-after-start')
 assert d['native']['attacker']['hero_modes']==[dict(id=28000002,cnt=0)]
 advance([dict(kind='hero',data=28000002,x=1,y=18)])
 error=reject(dict(kind='hero_mode',data=28000002,mode=1));save('display-hero-deployed')
 rows.append(dict(name='hero_mode_before_deployment',rejection=error,passed=True))
 (OUT/'display-report.json').write_text(json.dumps(dict(passed=True,cases=rows),indent=2)+'\n')
 print('display rules and original cards passed',flush=True)
if __name__=='__main__':main()
