"""Check same-tick actions in a single original mode tick, and Recall latency."""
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
 out=ROOT/'runs/unified-tick-v2-20261122';s,_=make_task();p=permanent_attack_profile(18);rows=[]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env:
  for h in p['heroes']:
   ident=h['type_id'];gear=[e['data'] for e in equipment_options(18,dict(data=ident,level=h['level'],name=record('heroes',ident)['name']))][:2]
   b=UnifiedBattle(env,s,p,dict(heroes=[dict(type_id=ident,count=1)],equipment=[dict(hero_type_id=ident,item_type_ids=gear)]))
   o=b.observation();pos=choose(o,'deploy_hero',resource=ident)
   from coc_battle.unified_actions import command,clean_execution
   deploy=clean_execution(command(o,pos))[0];before=env.frame['step']
   result=env.advance(1,[deploy,dict(kind='ability',data=ident,offset=0)],endpoint_only=True)
   assert len(result['commands'])==2 and all(c['result']==0 for c in result['commands']),result
   hero=next(u for u in env.policy_state()['entities'] if u['data']==ident and u.get('team')==0)
   assert hero['ability_used'],hero
   rows.append(dict(hero=ident,passed=True,route='single original mode tick; both commands offset0',before=before,after=env.frame['step'],commands=result['commands']))
  b=UnifiedBattle(env,s,p,dict(heroes=[dict(type_id=28000001,count=1)],spells=[dict(type_id=26000053,count=1)]))
  perform(b,[('deploy_hero',dict(resource=28000001))],wait=16)
  hero=next(u for u in env.policy_state()['entities'] if u['data']==28000001 and u.get('team')==0)
  o=b.observation();b.apply(o,choose(o,'cast_spell',resource=26000053,position=(hero['x_raw']/512,hero['y_raw']/512)))
  def has_redeploy():return any(a['choices'][0]['value']=='redeploy_recalled' for a in b.observation()['legal_actions'])
  assert not env.policy_state()['recalled_groups'] and not has_redeploy()
  cast_clock=env.frame['step'];delay=0
  while not env.policy_state()['recalled_groups']:
   assert not has_redeploy();perform(b,[],wait=1);delay+=1
   assert delay<120
  assert has_redeploy();available_clock=env.frame['step'];g=env.policy_state()['recalled_groups'][0];o=b.observation()
  b.apply(o,choose(o,'redeploy_recalled',source=g['source'],group=g['index']))
  assert env.frame['step']==available_clock+1 and not env.policy_state()['recalled_groups']
  recall=dict(passed=True,cast_clock=cast_clock,available_clock=available_clock,delay_ticks=delay,redeploy_clock=env.frame['step'],pending_redeploy_masked=True)
 report=dict(passed=True,hero_same_original_tick=rows,recall=recall);(out/'tick-order.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
