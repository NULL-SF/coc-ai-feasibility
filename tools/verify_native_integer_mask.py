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
 coords=[[x*256+dx,y*256+dy] for y in range(100) for x in range(100) for dx,dy in [(0,0),(255,0),(0,255),(255,255)]];rows=[]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True,max_resident_episodes=64) as env:
  for item in records:
   s=dict(item['scenario'],policy_position_subdivisions=2,policy_native_positions=True);env.reset(s,attack_options=fixed['profile'],army_plan=fixed['plan'])
   state=env.policy_state();probe=inspect(env.runtime,env.env.level,coords)
   assert [int(b==7) for b in probe['bits']]==[v for v in state['deployment_mask_half'] for _ in range(4)]
   o=SpatialObserver(env.initial_scenario,fixed['profile']).build(env.frame,state)
   ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='hero')
   legal=0
   for index,b in enumerate(probe['bits']):
    if b!=7:continue
    cell,corner=divmod(index,4);dx,dy=[(0,0),(255,0),(0,255),(255,255)][corner]
    a=native_actions(o,dict(resource=ri,count_index=0,cell=cell,offset_x=dx,offset_y=dy))[0]
    assert [int(a['x']*512),int(a['y']*512)]==coords[index];legal+=1
   rows.append(dict(layout_id=item['entry']['id'],legal=legal,points=len(coords),mismatches=0))
 report=dict(passed=True,layouts=len(rows),compared_points=len(coords)*len(rows),position_subdivisions=2,offset_range=[0,255],coverage_argument="Each deployment predicate receives raw>>8 or raw>>9 only. All65536 positions inside a half-tile share those indices; test all four extreme offsets independently on every half-tile of all43TRAIN/validation layouts.",results=rows,seconds=time.monotonic()-start)
 (ROOT/'native-integer-mask-verification.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='results'}))
if __name__=='__main__':main()
