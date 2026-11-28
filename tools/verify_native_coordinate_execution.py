"""Check actual command coordinates/results, then the failing real-time replay."""
import json,time
from copy import deepcopy
from pathlib import Path
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.audit_deployment_coordinates import api,ROOT,OUT,REPLAY
from native_coordinates import world_to_raw

def main():
 for _ in range(150):
  if not api('progress')['active']:break
  time.sleep(1)
 else:raise RuntimeError('Display did not initialize')
 original=json.loads(REPLAY.read_text())['scenario'];s=deepcopy(original);s['army']=[dict(data=4000000,count=80,level=8)];s['actions']=[];s['id']='native-coordinate-execution'
 # Genuine integer-native positions plus half-integer transport rounding ties.
 points=[(-1,256),(0,0),(1,1),(255,255),(256,256),(511,511),(512,512),(24320,17152),(24832,17152),(25344,17152),(25599,25599),(25600,17152),(.5,256),(2.5,256),(-.5,256)]
 actions=[dict(kind='troop',data=4000000,x=x/512,y=y/512) for x,y in points]
 host=[]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,reuse_runtime=True) as env:
  env.reset(s)
  for a in actions:
   result=env.advance(1,[dict(a,offset=0)],endpoint_only=True)['commands'];assert len(result)==1;host.append(result[0])
 display=api('create',dict(scenario=s,view_only=True));bid=display['battle_id'];visual=[]
 for a in actions:
  display=api('advance',dict(steps=1,actions=[dict(a,offset=0,battle_id=bid)],expected_battle_id=bid,view_only=True));assert display['battle_id']==bid
  visual.append(display['commands'][-1])
 compare=[]
 for a,h,v in zip(actions,host,visual):
  raw=[world_to_raw(a['x']),world_to_raw(a['y'])]
  assert [round(h['x']*512),round(h['y']*512)]==raw
  assert [round(v['x']*512),round(v['y']*512)]==raw
  assert h['result']==v['result'],(a,h,v)
  compare.append(dict(raw=raw,training_result=h['result'],display_result=v['result']))
 (OUT/'raw-coordinate-execution.json').write_text(json.dumps(dict(passed=True,cases=compare),indent=2));print('Native raw-coordinate execution passed',len(compare),flush=True)
 display=api('create',dict(scenario=original,view_only=True));bid=display['battle_id'];api('play',dict(playing=True,demo=True,view_only=True));end=max(a['step'] for a in original['actions'])+8;began=time.monotonic()
 while True:
  display=api('view-state');assert display['battle_id']==bid,'Replay scene replaced concurrently';assert not display.get('error'),display.get('error')
  if display['frame']['step']>=end or display['frame']['ended']:break
  if time.monotonic()-began>60:raise RuntimeError('Replay did not reach final command')
  time.sleep(.25)
 api('play',dict(playing=False,demo=True,view_only=True));commands=api('state')['commands'];failed=[c for c in commands if c['result']!=0]
 rows=[]
 for a,c in zip(original['actions'],commands):
  assert (a['kind'],a['data'])==(c['kind'],c['data'])
  assert [world_to_raw(a['x']),world_to_raw(a['y'])]==[round(c['x']*512),round(c['y']*512)]
  assert a['step']==c['clock'],(a,c)
  rows.append(dict(kind=c['kind'],data=c['data'],x=c['x'],y=c['y'],clock=c['clock'],result=c['result']))
 assert len(commands)==len(original['actions']), (len(commands),len(original['actions']))
 report=dict(passed=not failed,replay=original['id'],commands=rows,rejected_commands=failed,step=display['frame']['step'],playback_seconds=time.monotonic()-began)
 (OUT/'edge-realtime-execution.json').write_text(json.dumps(report,indent=2));assert not failed,failed
 print('Edge real-time replay passed',len(commands),'commands, exact raw positions and ticks',flush=True)
if __name__=='__main__':main()
