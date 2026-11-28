"""Exhaust new half-tile masks against independent raw-coordinate native queries."""
import json,time
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from coc_battle.spatial import SpatialObserver,native_actions
from tools.host_bionic_service import HostBionicService
from tools.deployment_native_probe import inspect
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
def main():
 torch.set_num_threads(1);start=time.monotonic()
 fixed=torch.load(ROOT/'tactical-control-long-baseline/imitation-096.pt',map_location='cpu',weights_only=False)['config']['fixed_attack']
 records=[r for r in json.loads((ROOT/'th11-complete-catalog.json').read_text())['eligible'] if r['split'] in ('train','validation')]
 coords=[[x*256+128,y*256+128] for y in range(100) for x in range(100)];rows=[]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True,max_resident_episodes=64) as env:
  for item in records:
   s=dict(item['scenario'],policy_position_subdivisions=2);env.reset(s,attack_options=fixed['profile'],army_plan=fixed['plan'])
   state=env.policy_state();probe=inspect(env.runtime,env.env.level,coords)
   assert state['deployment_mask_half']==[int(b==7) for b in probe['bits']]
   o=SpatialObserver(env.initial_scenario,fixed['profile']).build(env.frame,state)
   ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='hero')
   legal=0
   for cell,b in enumerate(probe['bits']):
    if b!=7:continue
    a=native_actions(o,dict(resource=ri,count_index=0,cell=cell))[0]
    assert [int(a['x']*512),int(a['y']*512)]==coords[cell];legal+=1
   rows.append(dict(layout_id=item['entry']['id'],legal=legal,points=len(coords),mismatches=0))
 report=dict(passed=True,layouts=len(rows),compared_points=len(coords)*len(rows),position_subdivisions=2,results=rows,seconds=time.monotonic()-start)
 (ROOT/'half-tile-mask-verification.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='results'}))
if __name__=='__main__':main()
