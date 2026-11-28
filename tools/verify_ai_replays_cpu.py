import json,pathlib
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
p=pathlib.Path('visualization/ai-replays');idx=json.loads((p/'index.json').read_text())
with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,reuse_runtime=True) as env:
 for row in idx['replays']:
  f=p/(row['id']+'.json');d=json.loads(f.read_text());sc=d['scenario'];env.reset(sc);results=[]
  while not env.frame['ended']:
   start=env.frame['step'];n=min(240,16000-start)
   actions=[dict(a,offset=a['step']-start) for a in sc['actions'] if start<=a['step']<start+n]
   for a in actions:a.pop('step')
   b=env.advance(n,actions,endpoint_only=True);results.extend(b['commands'])
  outcome=env.battle_outcome();d['verification']=dict(backend='host-bionic',outcome=outcome,ticks=env.frame['step'],command_results=[{k:c[k] for k in ['kind','data','clock','result'] if k in c} for c in results],three_star=outcome['stars']==3 and outcome['destruction']==100)
  f.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');row['verification']=d['verification'];print(row['id'],outcome,flush=True)
(p/'index.json').write_text(json.dumps(idx,ensure_ascii=False,indent=2)+'\n')
