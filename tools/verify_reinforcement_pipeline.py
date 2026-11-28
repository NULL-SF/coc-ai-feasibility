"""Exercise donated/owned spell stocks and original siege unload on CPU native."""
import json,gzip,pickle
from pathlib import Path
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle,compile_army_plan
from coc_battle.spatial import SpatialObserver,native_actions
ROOT=Path('runs/attack-model-research-20261119-max');OUT=ROOT/'reinforcement-integration'
def main():
 fixed=json.loads((OUT/'th11-fixed-complete-plan.json').read_text());p=fixed['profile'];plan=fixed['plan']
 with gzip.open(ROOT/'fixed-army-anchors/th11-cases.pkl.gz','rb') as f:case=pickle.load(f)[0]['case']
 s=compile_army_plan(case['scenario'],p,plan);avatar=s['attacker'];assert avatar['castle_used']==35 and avatar['castle_used_sp']==2 and avatar['castle_used_sm']==1
 report=dict(compiled_castle=dict(troops=avatar['castle_used'],spells=avatar['castle_used_sp'],siege=avatar['castle_used_sm']),checks=[])
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  def reset():
   env.reset(case['scenario'],attack_options=p,army_plan=plan);return SpatialObserver(env.initial_scenario,p)
  observer=reset()
  def obs():return observer.build(env.frame,env.policy_state())
  def stock(ident):return next((r['count'] for r in env.policy_state()['donations'] if r['data']==ident),0)
  def owned(ident):return next(r['count'] for r in env.frame['inventory'] if r['data']==ident)
  first=obs();spell=[r for r in first['resources'] if r['kind']=='spell' and r['type_id']==26000002];print('initial spells',[(r['source'],r['level']) for r in spell],flush=True);assert {r['source'] for r in spell}=={'army','donated'}
  before=(owned(26000002),stock(26000002));o=obs();ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='spell' and r['type_id']==26000002 and r['source']=='donated');commands=native_actions(o,dict(resource=ri,count_index=0,cell=24*48+24));batch=env.advance(8,commands,endpoint_only=True);observer.record(batch['commands']);print('donated result',batch['commands'],before,(owned(26000002),stock(26000002)),flush=True)
  assert all(c['result']==0 for c in batch['commands']);assert stock(26000002)==before[1]-1 and owned(26000002)==before[0];assert any(c.get('source')=='donated' for c in batch['commands']);report['checks'].append('Donated spell consumes only donated stock; native source metadata retained')
  o=obs();ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='spell' and r['type_id']==26000002 and r['source']=='army');batch=env.advance(8,native_actions(o,dict(resource=ri,count_index=0,cell=24*48+25)),endpoint_only=True);observer.record(batch['commands']);assert all(c['result']==0 for c in batch['commands']);assert owned(26000002)==before[0]-1 and stock(26000002)==0;report['checks'].append('Owned spell consumes only own stock')
  def drain_cargo():
   for _ in range(60):
    if stock(4000005)==0:return
    if env.frame['ended']:break
    env.advance(8,[],endpoint_only=True)
   assert stock(4000005)==0,'Original cargo release did not finish'
  observer=reset();o=obs();ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='siege' and r['source']=='donated');batch=env.advance(8,native_actions(o,dict(resource=ri,count_index=0,cell=24*48+1)),endpoint_only=True);observer.record(batch['commands']);print('siege',batch['commands'],flush=True);assert all(c['result']==0 for c in batch['commands']);o=obs();assert not any(r['kind']=='siege' for r in o['resources']);unload=next(i for i,r in enumerate(o['resources']) if r['kind']=='unload');troops_before=stock(4000005);batch=env.advance(8,native_actions(o,dict(resource=unload,count_index=0)),endpoint_only=True);observer.record(batch['commands']);print('unload',batch['commands'],'troop stock',troops_before,stock(4000005),flush=True);assert all(c['result']==0 for c in batch['commands']);drain_cargo();assert stock(4000005)==0;assert stock(26000002)==1;report['checks'].append('Donated siege deploys once; active unload releases troop cargo without consuming donated spell')
  observer=reset();o=obs();ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='siege');batch=env.advance(8,native_actions(o,dict(resource=ri,count_index=0,cell=24*48+1)),endpoint_only=True);observer.record(batch['commands'])
  for _ in range(80):
   if stock(4000005)==0 or env.frame['ended']:break
   env.advance(160,[],endpoint_only=True)
  assert stock(4000005)==0,'Carrier destruction did not release troop cargo';assert stock(26000002)==1
  report['checks'].append('Original siege destruction/automatic completion releases cargo; donated spell remains independently available')
  observer=reset();o=obs();ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='reinforcement');batch=env.advance(8,native_actions(o,dict(resource=ri,count_index=0,cell=24*48+1)),endpoint_only=True);observer.record(batch['commands']);print('direct castle',batch['commands'],flush=True);assert all(c['result']==0 for c in batch['commands']);drain_cargo();assert stock(4000005)==0 and stock(26000002)==1;report['checks'].append('Direct castle deployment releases troops, not donated spell')
  from training.layout_tasks import attack_profile
  p12=attack_profile(12);plan12=json.loads(json.dumps(plan));plan12['reinforcements']=[];plan12['army'].append(dict(type_id=4000062,count=1))
  env.reset(case['scenario'],attack_options=p12,army_plan=plan12);own_observer=SpatialObserver(env.initial_scenario,p12);o=own_observer.build(env.frame,env.policy_state());ri=next(i for i,r in enumerate(o['resources']) if r['kind']=='siege' and r['source']=='army');batch=env.advance(8,native_actions(o,dict(resource=ri,count_index=0,cell=24*48+1)),endpoint_only=True);assert all(c['result']==0 for c in batch['commands']);own_observer.record(batch['commands']);assert not any(r['kind']=='siege' for r in own_observer.build(env.frame,env.policy_state())['resources']);report['checks'].append('Self-owned siege uses own stock and suppresses further siege choices')
 report.update(passed=True,backend='host-bionic original CPU',scope='Native integration checks; unchanged battle algorithms, not a new official-client parity claim.');(OUT/'native-integration-verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
