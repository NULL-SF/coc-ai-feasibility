"""Exercise the actual 8766 visual command path for every validation replay."""
import json,time,urllib.request
from pathlib import Path
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
def api(path,data=None):
 req=urllib.request.Request('http://127.0.0.1:8766/api/'+path,data=json.dumps(data).encode() if data is not None else None,headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req,timeout=150))
def main():
 for _ in range(150):
  if not api('progress')['active']:break
  time.sleep(1)
 else:raise RuntimeError('Display startup did not finish')
 rows=json.loads((ROOT/'validation-replays-096.json').read_text());rows.sort(key=lambda r:r['layout_id']!='9bc7a6807645b61b24e32a37');results=[]
 for row in rows:
  replay=json.loads((Path('visualization/ai-replays')/(row['id']+'.json')).read_text());scenario=replay['scenario'];state=api('create',dict(scenario=scenario,view_only=True));end=max(a['step'] for a in scenario['actions'])+8
  while state['frame']['step']<end and not state['frame']['ended']:
   start=state['frame']['step'];n=min(240,end-start);actions=[dict({k:v for k,v in a.items() if k!='step'},offset=a['step']-start) for a in scenario['actions'] if start<=a['step']<start+n]
   state=api('advance',dict(steps=n,actions=actions,view_only=True))
  commands=state['commands'];failed=[c for c in commands if c['result']!=0];donated=[c for c in commands if c['kind']=='spell' and c.get('source')=='donated'];expected=[a for a in scenario['actions'] if a['kind']=='spell' and a.get('source')=='donated']
  assert not state.get('error'),(row['id'],state.get('error'))
  assert len(donated)==len(expected),(row['id'],donated,expected)
  for c in donated:assert c['donated_level']==next(a['lvl'] for a in scenario['attacker']['alliance_units'] if a['id']==c['data'])
  result=dict(replay=row['id'],step=state['frame']['step'],commands=len(commands),rejected_commands=len(failed),failed_commands=failed,donated_spells=donated);results.append(result);(ROOT/'validation-replay-verification/display-donated-spells.json').write_text(json.dumps(dict(complete=len(results)==8,results=results),indent=2));print(json.dumps(result),flush=True)
 assert all(r['rejected_commands']==0 for r in results),'Donated spells passed, but other display commands failed; inspect report'
 print('All eight actual display command paths passed',flush=True)
if __name__=='__main__':main()
