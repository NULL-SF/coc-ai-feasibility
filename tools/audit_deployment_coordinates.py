"""Compare identical native deployment queries and commands in training/display."""
import json,urllib.request,time
from pathlib import Path
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.deployment_native_probe import inspect
from android_art_bridge import ArtNativeRuntime
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
OUT=ROOT/'deployment-parity';OUT.mkdir(exist_ok=True)
REPLAY=Path('visualization/ai-replays/validation-th11-4acb0de047bc094707ad20f8.json')
def api(path,data=None):
 req=urllib.request.Request('http://127.0.0.1:8766/api/'+path,data=json.dumps(data).encode() if data is not None else None,headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req,timeout=150))
def main():
 replay=json.loads(REPLAY.read_text());s=replay['scenario'];coords=[[x*512+256,y*512+256] for y in range(48) for x in range(48)];report={}
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env:
  env.reset(s);report['training_initial']=inspect(env.runtime,env.env.level,coords)
  report['training_steps']=[]
  for start in range(0,56,8):
   actions=[dict({k:v for k,v in a.items() if k!='step'},offset=a['step']-start) for a in s['actions'] if start<=a['step']<start+8]
   batch=env.advance(8,actions,endpoint_only=True);report['training_steps'].append(dict(step=env.frame['step'],commands=batch['commands'],probe=inspect(env.runtime,env.env.level,coords)))
 state=api('create',dict(scenario=s,view_only=True));metadata=json.loads(Path('native-engine-research/international-18.647.5/native-scene-battle-load.json').read_text());r=ArtNativeRuntime(state['pid']);level=int(metadata['level_after'],16)
 try:
  report['display_initial']=inspect(r,level,coords);report['display_steps']=[]
  for start in range(0,56,8):
   actions=[dict({k:v for k,v in a.items() if k!='step'},offset=a['step']-start) for a in s['actions'] if start<=a['step']<start+8]
   state=api('advance',dict(steps=8,actions=actions,view_only=True));report['display_steps'].append(dict(step=state['frame']['step'],commands=state['commands'],probe=inspect(r,level,coords)))
 finally:r.session.detach()
 summary=[]
 for label,a,b in [('initial',report['training_initial'],report['display_initial'])]+[(str(a['step']),a['probe'],b['probe']) for a,b in zip(report['training_steps'],report['display_steps'])]:
  diff=[dict(x=i%48,y=i//48,training=x,display=y) for i,(x,y) in enumerate(zip(a['bits'],b['bits'])) if x!=y];summary.append(dict(stage=label,training_map=a['map_size'],display_map=b['map_size'],training_cached=a['cached'],display_cached=b['cached'],different_cells=len(diff),differences=diff))
 report['comparison']=summary;(OUT/'edge-initial-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps([{k:v for k,v in x.items() if k!='differences'} for x in summary]),flush=True)
 print('training commands',sum((x['commands'] for x in report['training_steps']),[]));print('display commands',report['display_steps'][-1]['commands'])
if __name__=='__main__':main()
