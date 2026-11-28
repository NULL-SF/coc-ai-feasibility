"""Exhaust native tile/subtile predicates across source layouts and both hosts."""
import json,time,hashlib
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from coc_battle.spatial import SpatialObserver,SIZE,SCHEMA,native_actions
from tools.host_bionic_service import HostBionicService
from tools.deployment_native_probe import inspect
from tools.audit_deployment_coordinates import api
from android_art_bridge import ArtNativeRuntime
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');OUT=ROOT/'deployment-parity'
def main():
 torch.set_num_threads(1)
 catalog=json.loads((ROOT/'th11-complete-catalog.json').read_text());records=[r for r in catalog['eligible'] if r['split'] in ('train','validation')]
 source=torch.load(ROOT/'tactical-control-categorical/imitation-096.pt',map_location='cpu',weights_only=False);fixed=source['config']['fixed_attack']
 coords=[[x*512+256,y*512+256] for y in range(50) for x in range(50)]
 half=[[x*256+128,y*256+128] for y in range(100) for x in range(100)]
 edge_values=[-1,0,1,127,128,255,256,257,511,512,513,24319,24320,24575,24576,24831,24832,25343,25344,25598,25599,25600,25601]
 edges=[[x,y] for y in edge_values for x in edge_values];points=coords+half+edges;results=[];start=time.monotonic();OUT.mkdir(exist_ok=True)
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True,max_resident_episodes=64) as env:
  for item in records:
   s=item['scenario'];env.reset(s,attack_options=fixed['profile'],army_plan=fixed['plan']);head=inspect(env.runtime,env.env.level,points);state=env.policy_state();obs=SpatialObserver(env.initial_scenario,fixed['profile']).build(env.frame,state)
   assert obs['grid'].shape[-2:]==(50,50) and obs['schema_version']==SCHEMA
   assert state['deployment_mask']==[int(v==7) for v in head['bits'][:2500]]
   mask=next(r['position_mask'] for r in obs['resources'] if r['kind']=='hero');assert mask.reshape(-1).astype(int).tolist()==state['deployment_mask']
   ri=next(i for i,r in enumerate(obs['resources']) if r['kind']=='hero');roundtrips=0
   for cell,bits in enumerate(head['bits'][:2500]):
    if bits!=7:continue
    a=native_actions(obs,dict(resource=ri,count_index=0,cell=cell))[0]
    assert [round(a['x']*512),round(a['y']*512)]==coords[cell];roundtrips+=1
   sc=env.initial_scenario;display=api('create',dict(scenario=sc,view_only=True));metadata=json.loads(Path('native-engine-research/international-18.647.5/native-scene-battle-load.json').read_text());r=ArtNativeRuntime(display['pid'])
   try:
    visual=inspect(r,int(metadata['level_after'],16),points)
    functions={}
    memory=Path('native-engine-research/international-18.647.5/libg-init-memory.bin').read_bytes()
    for off,n in [(0xfc72c0,0x25),(0xfc7670,0x62),(0xfc72f0,0x36b)]:
     h=bytes(env.runtime.mem_read(env.runtime.base+off,n));v=bytes(r.mem_read(r.base+off,n));p=memory[off:off+n]
     assert h==v==p,hex(off)
     functions[hex(off)]=hashlib.sha256(h).hexdigest()
   finally:r.session.detach()
   assert api('view-state')['battle_id']==display['battle_id'],'Display replaced concurrently; rerun without mixing scenes'
   differences=[i for i,(a,b) in enumerate(zip(head['bits'],visual['bits'])) if a!=b]
   row=dict(layout_id=item['entry']['id'],split=item['split'],map_size=head['map_size'],raw_bounds=head['raw_bounds'],points=len(points),tile_centers=2500,half_tile_centers=10000,boundary_points=len(edges),different_points=len(differences),different_examples=[dict(raw=points[i],training=head['bits'][i],display=visual['bits'][i]) for i in differences[:20]],legal_tile_centers=roundtrips,legal_outer_tile_centers=sum(b==7 and (i%50>=48 or i//50>=48) for i,b in enumerate(head['bits'][:2500])),native_code_sha256=functions)
   results.append(row);(OUT/'full-extent-progress.json').write_text(json.dumps(dict(completed=len(results),total=len(records),seconds=time.monotonic()-start,results=results),indent=2));print(item['entry']['id'],len(results),'different',len(differences),flush=True)
   assert not differences,row
 report=dict(passed=True,observation_schema=SCHEMA,grid_size=[SIZE,SIZE],units_per_tile=512,layouts=len(results),points_per_layout=len(points),total_compared_points=sum(r['points'] for r in results),scope='Native placement predicates and coordinates only; no model outcome selection or test-layout evaluation.',results=results,seconds=time.monotonic()-start)
 (OUT/'full-extent-parity.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='results'}),flush=True)
if __name__=='__main__':main()
