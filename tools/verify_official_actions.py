"""Verify dynamic official alternatives and mode switching in actual native battles."""
import json
from pathlib import Path
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from tools.host_bionic_service import HostBionicService
from tools.verify_unified_native import choose
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from original_mechanics_observer import attach

OUT=Path('runs/official-actions-v3-20261123')
def ops(b):return {a['choices'][0]['value'] for a in b.observation()['legal_actions']}
def act(b,op,**kw):
 o=b.observation();return b.apply(o,choose(o,op,**kw))
def rejected(fn):
 try:fn()
 except ValueError:return
 raise AssertionError('Forbidden command accepted')
def main():
 OUT.mkdir(parents=True,exist_ok=True);rows=[];s,_=make_task();p=permanent_attack_profile(18)
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  for source in ('army','donated'):
   for first in ('deploy_siege','deploy_reinforcements'):
    plan=dict(army=[dict(type_id=4000000,count=3)]+([dict(type_id=4000051,count=1)] if source=='army' else []),reinforcements=[dict(type_id=4000000,count=3)]+([dict(type_id=4000051,count=1)] if source=='donated' else []))
    b=UnifiedBattle(env,s,p,plan);observer=attach(env.runtime)
    assert {'deploy_siege','deploy_reinforcements'}<=ops(b)
    stale=b.observation();stale_action=choose(stale,'deploy_reinforcements' if first=='deploy_siege' else 'deploy_siege')
    result=act(b,first)
    assert not ({'deploy_siege','deploy_reinforcements'}&ops(b))
    rejected(lambda:b.apply(stale,stale_action))
    rejected(lambda:env.advance(1,[dict(kind='reinforcement',data=16000000,x=1,y=24)]))
    rejected(lambda:env.execute_commands([dict(kind='siege',data=4000051,source=source,x=1,y=24)]))
    if first=='deploy_siege':
     assert 'unload_siege' in ops(b);act(b,'unload_siege')
     assert not ({'deploy_siege','deploy_reinforcements'}&ops(b))
    env.advance(160,[],endpoint_only=True)
    events=observer.exports_sync.events();born=[e for e in events if e.get('castle_birth') and e.get('data')==4000000]
    assert len(born)==3,(source,first,events)
    observer.unload()
    rows.append(dict(source=source,first=first,commands=env.command_log,cargo_births=born,passed=True));print(source,first,'passed',flush=True)
  # Real native rejection must not lock the alternatives.
  b=UnifiedBattle(env,s,p,plan)
  r=env.advance(1,[dict(kind='siege',data=4000051,source='donated',x=-60,y=-60)],endpoint_only=True)
  assert r['commands'][0]['result']!=0,r
  b.observer.record(r['commands']);assert {'deploy_siege','deploy_reinforcements'}<=ops(b)
  rows.append(dict(name='failed_native_command_does_not_lock',commands=r['commands'],passed=True))
  # Empty castle and spell-only castle never expose a flag.
  for reinforcements in ([],[dict(type_id=26000000,count=1)]):
   b=UnifiedBattle(env,s,p,dict(army=[dict(type_id=4000051,count=1)],reinforcements=reinforcements))
   assert 'deploy_reinforcements' not in ops(b) and 'deploy_siege' in ops(b)
   if reinforcements:assert 'cast_spell' in ops(b)
  # Official mode command, before and after another troop starts the battle.
  plan=dict(army=[dict(type_id=4000000,count=3)],heroes=[dict(type_id=28000002,count=1)],hero_modes=[dict(hero_type_id=28000002,mode=0)])
  b=UnifiedBattle(env,s,p,plan)
  assert 'set_hero_mode' in ops(b);act(b,'set_hero_mode',hero=28000002,mode=1)
  assert env.policy_state()['hero_modes']==[dict(id=28000002,cnt=1)]
  act(b,'deploy_troop',resource=4000000)
  act(b,'wait',quantity=120)
  assert b.observation()['context']['remaining_seconds']<=180
  act(b,'set_hero_mode',hero=28000002,mode=0)
  assert env.policy_state()['hero_modes']==[dict(id=28000002,cnt=0)]
  act(b,'deploy_hero',resource=28000002)
  assert 'set_hero_mode' not in ops(b)
  rejected(lambda:env.advance(1,[dict(kind='hero_mode',data=28000002,mode=1)]))
  rows.append(dict(name='hero_mode_until_own_deployment',commands=env.command_log,passed=True))
 report=dict(passed=True,apk='18.647.5',cases=rows)
 (OUT/'native-report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
