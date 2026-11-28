"""Verify read-only runtime observations against actual 18.647.5 battles."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from coc_battle.entity_schema import attr,registry_manifest
from coc_battle.unified_actions import resolve
from tools.host_bionic_service import HostBionicService
from tools.verify_unified_native import choose
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from training.unified_transport import prepare,restore
from training.unified_v3_policy import UnifiedV3Policy
from training.v3_set_encoder import typed_json

OUT=ROOT/'runs/runtime-observation-20261123'
def main():
 OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.manual_seed(93)
 report=dict(engine='18.647.5',checks=[],registry_hash=registry_manifest()['sha256'])
 def save(name,**kw):
  report['checks'].append(dict(name=name,**kw));(OUT/'integration.json').write_text(json.dumps(report,indent=2)+'\n');print(name,kw,flush=True)
 s,_=make_task(budget=6);p=permanent_attack_profile(18)
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  def apply(b,op,**kw):
   o=b.observation();return b.apply(o,choose(o,op,**kw))
  b=UnifiedBattle(env,s,p,dict(army=[dict(type_id=4000000,count=8)],spells=[dict(type_id=i,count=1) for i in (26000002,26000005,26000016)]))
  apply(b,'deploy_troop',quantity=8)
  for i in (26000002,26000005,26000016):apply(b,'cast_spell',resource=i)
  before={u['id']:u for u in env.policy_state()['entities'] if u['kind']==7}
  assert len(before)==3 and all('effect_remaining_ms' in u and u['hp_status']=='not_applicable' for u in before.values())
  apply(b,'wait',quantity=60)
  after={u['id']:u for u in env.policy_state()['entities'] if u['kind']==7}
  assert all(after[k]['effect_age_ticks']>u['effect_age_ticks'] and after[k]['effect_remaining_ms']<u['effect_remaining_ms'] for k,u in before.items() if k in after)
  observation=b.observation()
  effects=[n for n in observation['typed_entities']['entities'] if n['kind']=='effect']
  assert any(any(a['key']=='effect_remaining_ms' and a['status']=='known' for a in n['attributes']) for n in effects)
  assert all(next(a for a in n['attributes'] if a['key']=='hp')['status']=='not_applicable' for n in effects if n['type_id']//1000000==26)
  save('native_spell_timers_and_hp_applicability',before=[{k:u[k] for k in ('data','effect_remaining_ms','effect_age_ticks')} for u in before.values()],after=[{k:u[k] for k in ('data','effect_remaining_ms','effect_age_ticks')} for u in after.values()])
  packed=restore(prepare(observation,{},wire=True),{})
  assert typed_json(observation['typed_entities']['entities'])==typed_json(packed['typed_entities']['entities'])
  model=UnifiedV3Policy().to('cuda:2')
  action,lp,_,_=model.act(packed,generator=torch.Generator(device=model.device).manual_seed(93));resolve(packed,action)
  replay=model.evaluate_batch([packed],[action])[0];assert abs(float(replay.detach())-lp)<1e-3
  (-replay.sum()).backward();assert any(q.grad is not None and q.grad.abs().sum()>0 for q in model.backbone.entity_encoder.parameters())
  save('v3_ipc_action_replay_backward',replay_error=abs(float(replay.detach())-lp),layout=model.backbone.last_layout)
  b=UnifiedBattle(env,s,p,dict(army=[dict(type_id=4000000,count=4)],heroes=[dict(type_id=28000001,count=1)],equipment=[dict(hero_type_id=28000001,item_type_ids=[90000039])],spells=[dict(type_id=26000053,count=1)]))
  apply(b,'deploy_troop',quantity=4);apply(b,'deploy_hero',resource=28000001);apply(b,'wait',quantity=80);apply(b,'activate_hero_ability',resource=28000001)
  a=env.policy_state();clones={u['id']:u for u in a['entities'] if u.get('is_clone')}
  assert len(clones)==2 and all(u['lifetime_remaining_ticks']>0 for u in clones.values())
  q=next(u for u in a['entities'] if u['data']==28000001 and not u.get('is_clone'))
  active=[e for e in q['runtime_effects'] if e['attributes'].get('effect_active')]
  assert active and all('effect_time_since_activation_ms' in e['attributes'] for e in active)
  apply(b,'wait',quantity=60);a2=env.policy_state();later={u['id']:u for u in a2['entities'] if u.get('is_clone')}
  assert all(later[i]['lifetime_remaining_ticks']<u['lifetime_remaining_ticks'] for i,u in clones.items())
  obs=b.observation();clone_nodes=[n for n in obs['typed_entities']['entities'] if any(a['key']=='source' and a.get('raw_value')=='source:cloned' for a in n['attributes'])]
  assert len(clone_nodes)==2 and all(any(c['kind']=='effect' for c in n['configuration']) for n in clone_nodes)
  q2=next(u for u in a2['entities'] if u['id']==q['id'])
  for _ in range(4):
   if any(not e['attributes'].get('effect_active',True) for e in q2['runtime_effects']):break
   apply(b,'wait',quantity=60);a2=env.policy_state();q2=next(u for u in a2['entities'] if u['id']==q['id'])
  assert any(not e['attributes'].get('effect_active',True) for e in q2['runtime_effects']),q2['runtime_effects']
  save('mirror_lifetime_and_ability_expiration',before=[u['lifetime_remaining_ticks'] for u in clones.values()],after=[u['lifetime_remaining_ticks'] for u in later.values()],effects=q2['runtime_effects'])
  units=[u for u in a2['entities'] if u.get('team')==0];xy=(sum(u['x_raw'] for u in units)/len(units)/512,sum(u['y_raw'] for u in units)/len(units)/512)
  apply(b,'cast_spell',resource=26000053,position=xy);apply(b,'wait',quantity=90)
  groups=env.policy_state()['recalled_groups'];assert groups
  assert all('runtime_effects' in u and 'hp_status' in u for g in groups for u in g['units'])
  obs=b.observation();recall=next(x for x in obs['legal_actions'] if x['choices'][0]['value']=='redeploy_recalled');members=recall['choices'][-1]['node']['configuration']
  assert len(members)==len(groups[0]['units'])
  save('recall_member_runtime_state',member_count=len(members),held_clone_count=sum(u.get('is_clone',False) for g in groups for u in g['units']))
  st=deepcopy(s);st['defender']['town_hall_lvl']=17;next(o for o in st['layout']['buildings'] if o['data']==1000001)['lvl']=17;st['layout']['traps']=[dict(id=504000000,data=12000000,lvl=0,x=3,y=24)]
  b=UnifiedBattle(env,st,p,dict(army=[dict(type_id=4000000,count=8)]))
  assert not any(n['kind']=='trap' for n in b.observation()['typed_entities']['entities'])
  apply(b,'deploy_troop',quantity=8)
  seen=[]
  for _ in range(8):
   apply(b,'wait',quantity=40);obs=b.observation();seen=[n for n in obs['typed_entities']['entities'] if n['kind']=='trap']
   if any(any(a['key']=='trap_spent' and a['raw_value'] for a in n['attributes']) for n in seen):break
  assert seen and any(any(a['key']=='trap_triggered' and a['raw_value'] for a in n['attributes']) for n in seen)
  assert any(any(a['key']=='trap_spent' and a['raw_value'] for a in n['attributes']) for n in seen)
  save('trap_hidden_triggered_spent_memory',traps=[dict(type_id=n['type_id'],fields={a['key']:a['raw_value'] for a in n['attributes'] if a['key'] in ('runtime_present','trap_triggered','trap_spent')}) for n in seen])
  targets=[]
  for _ in range(4):
   apply(b,'wait',quantity=180)
   targets=[u for u in env.policy_state()['entities'] if u.get('attack_targets')]
   if targets:break
  assert targets
  obs=b.observation();bound=[c for n in obs['typed_entities']['entities'] for c in n['configuration'] if c['role']=='attack_target']
  assert bound
  save('native_visible_attack_target_binding',owners=len(targets),bound_targets=len(bound))
 report['passed']=True;(OUT/'integration.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
