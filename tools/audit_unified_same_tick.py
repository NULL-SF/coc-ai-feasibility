"""Probe original engine capability only; v2 actor does not use same-tick feedback."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from tools.verify_unified_native import choose,perform
from tools.host_bionic_service import HostBionicService
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from full_configuration import equipment_options
from original_data_catalog import record

def main():
 out=ROOT/'runs/unified-tick-v2-20261122';out.mkdir(exist_ok=True,parents=True);s,_=make_task();p=permanent_attack_profile(18);rows=[]
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  for h in p['heroes']:
   hero=h['type_id'];gear=[e['data'] for e in equipment_options(18,dict(data=hero,level=h['level'],name=record('heroes',hero)['name']))][:2]
   plan=dict(army=[dict(type_id=4000000,count=1)],heroes=[dict(type_id=hero,count=1)],equipment=[dict(hero_type_id=hero,item_type_ids=gear)])
   b=UnifiedBattle(env,s,p,plan);o=b.observation();clock=o['context']['clock'];from coc_battle.unified_actions import command,clean_execution
   env.execute_commands(clean_execution(command(o,choose(o,'deploy_hero',resource=hero))));o=b.observation()
   assert o['context']['clock']==clock
   allowed=any(x['choices'][0]['value']=='activate_hero_ability' for x in o['legal_actions'])
   r=env.execute_commands([dict(kind='ability',data=hero)])
   assert len(r['commands'])==1 and (r['commands'][0]['result']==0)==allowed,(hero,allowed,r)
   rows.append(dict(hero=hero,equipment=gear,clock=clock,mask=allowed,commands=r['commands']));print(json.dumps(rows[-1]),flush=True)
 (out/'same-tick-heroes.json').write_text(json.dumps(dict(passed=True,results=rows),indent=2)+'\n')
if __name__=='__main__':main()
