"""Observe Wizard and Electro Dragon effects in the pinned original engine."""
import argparse,json,time,collections
from pathlib import Path
import numpy as np
from coc_battle import HeadlessBattle,validate_army_plan
from coc_battle.spatial import SpatialObserver,native_actions
from coc_battle.entity_schema import table_for
from original_data_catalog import record
from tools.host_bionic_service import HostBionicService


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 data=json.loads(Path('visualization/ai-replays/hybrid240-train-7de39e42c60c2680139d1a34.json').read_text())
 from training.curriculum import make_task
 scenario,_=make_task();profile=data['profile']
 # Passive, closely spaced buildings keep attackers alive and give the chain
 # multiple possible targets. This is a dedicated observation fixture only.
 scenario['layout']['buildings']=[dict(id=500000000,data=1000001,lvl=10,x=23,y=23),
  dict(id=500000001,data=1000005,lvl=10,x=20,y=23),
  dict(id=500000002,data=1000003,lvl=10,x=23,y=20)]
 scenario['layout']['traps']=[];scenario['layout']['heroFlags']=[];scenario['layout']['units']=[]
 scenario.setdefault('defender',{})['town_hall_lvl']=10
 scenario.update(policy_input_encoding='typed-entities-v1',policy_entity_set_current=True,
                 policy_native_positions=True,policy_position_subdivisions=2)
 cases=[]
 with HostBionicService() as host,HeadlessBattle(backend='host-bionic',host_service=host,policy_observer=True,reuse_runtime=True) as env:
  for ident,name in ((4000006,'Wizard'),(4000059,'Electro Dragon')):
   plan=dict(schema_version='coc-army-plan-v1',army=[dict(type_id=ident,count=4)],spells=[],heroes=[],reinforcements=[],equipment=[],hero_modes=[])
   validate_army_plan(plan,profile);env.reset(scenario,attack_options=profile,army_plan=plan)
   observer=SpatialObserver(env.initial_scenario,profile);obs=observer.build(env.frame,env.policy_state())
   idx=next(i for i,r in enumerate(obs['resources']) if r['type_id']==ident and r['kind']=='troop')
   cells=np.flatnonzero(obs['resources'][idx]['position_mask'])
   cell=int(min(cells,key=lambda v:abs(int(v)%100-50)+abs(int(v)//100-10)))
   command=native_actions(obs,dict(resource=idx,count_index=2,cell=cell,offset_x=128,offset_y=128))
   counts=collections.Counter();seen={};commands=[];start=time.monotonic();samples=0
   previous_hp={row['id']:row.get('hp_raw') for row in env.frame['entities'] if row['kind']==0 and row.get('hp_raw') is not None}
   hp_changes=[]
   for i in range(400):
    if env.frame['ended']:break
    result=env.advance(8,command if i==0 else [],endpoint_only=True);commands.extend(result['commands'])
    state=env.policy_state();samples+=1
    for building in (r for r in env.frame['entities'] if r['kind']==0 and r.get('hp_raw') is not None):
     prior=previous_hp.get(building['id']);hp=building['hp_raw']
     if prior is not None and hp<prior:hp_changes.append(dict(step=env.frame['step'],id=building['id'],type_id=building['data'],before=prior,after=hp))
     previous_hp[building['id']]=hp
    for row in state['entities']:
     try:table=table_for(row['data'])
     except (ValueError,KeyError):continue
     if table not in ('projectiles','spells'):continue
     ident2=row['data'];counts[(table,ident2)]+=1
     if ident2 not in seen:
      meta=record(table,ident2);seen[ident2]=dict(type_id=ident2,table=table,name=meta['name'],example_fields=sorted(row.keys()),sample=row)
   assert all(r['result']==0 for r in commands),commands
   cases.append(dict(unit=name,ticks=env.frame['step'],samples=samples,seconds=time.monotonic()-start,
      effects=[dict(**seen[ident2],sample_count=n) for (table,ident2),n in counts.most_common()],hp_changes=hp_changes,
      commands=[{k:v for k,v in c.items() if k!='pointer'} for c in commands]))
   print(json.dumps({'unit':name,'ticks':env.frame['step'],'samples':samples,'hp_events':len(hp_changes),'damaged_buildings':len({x['id'] for x in hp_changes}),'effects':[(seen[i]['name'],n) for (_,i),n in counts.most_common()]},ensure_ascii=False),flush=True)
 result=dict(cases=cases,scope='Two short synthetic passive-target cases, each four units, sampled every eight native ticks. Absence is not proof of no runtime object; attacker attribution and target/chain information are unavailable.')
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
