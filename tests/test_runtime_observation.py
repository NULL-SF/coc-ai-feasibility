from copy import deepcopy
import unittest
import torch
from coc_battle.spatial import SpatialObserver
from coc_battle.entity_observation import node
from coc_battle.entity_schema import attr,registry_manifest
from coc_battle.runtime_observation import runtime_attributes,runtime_children
from training.curriculum import make_task
from training.unified_transport import prepare,restore
from training.v3_set_encoder import typed_json,RecursiveSetEncoder

class RuntimeObservationTests(unittest.TestCase):
 def observer(self):
  s,p=make_task();s['policy_input_encoding']='typed-entities-v1';return SpatialObserver(s,p)
 def observe(self,observer,entities,step=0):
  return observer.build(dict(step=step,ended=False,destruction=0,inventory=[]),dict(observation_step=step,entities=entities,deployment_mask=[1]*2500))
 def test_hp_absence_unknown_and_spell_timers_are_distinct(self):
  row=dict(id=507000000,data=26000002,kind=7,x_raw=512,y_raw=1024,level=7,hp_status='not_applicable',effect_remaining_ms=1500,effect_age_ticks=42,runtime_present=True)
  out=self.observe(self.observer(),[row]);n=next(n for n in out['typed_entities']['entities'] if n['type_id']==26000002);values={a['key']:a for a in n['attributes']}
  self.assertEqual(values['hp']['status'],'not_applicable');self.assertEqual(values['effect_remaining_ms']['raw_value'],1500)
  unknown=deepcopy(row);unknown['hp_status']='unknown'
  other=self.observe(self.observer(),[unknown]);n2=next(n for n in other['typed_entities']['entities'] if n['type_id']==26000002)
  self.assertNotEqual(typed_json([n]),typed_json([n2]))
 def test_effect_members_keep_state_and_duplicate_multiplicity(self):
  effect=dict(type_id=86000075,attributes=dict(level=10,effect_active=True,effect_activation_count=1,effect_duration_remaining_ms=850))
  row=dict(runtime_effects=[effect,deepcopy(effect)],lifetime_remaining_ticks=300)
  children=runtime_children(row);self.assertEqual(len(children),2)
  n=node(28000001,'unit',attributes=runtime_attributes(row),children=children)
  self.assertEqual(len(typed_json([n])[0]['configuration'].members),2)
  self.assertEqual(next(a for a in children[0]['attributes'] if a['key']=='effect_duration_remaining_ms')['raw_value'],850)
  with self.assertRaises(ValueError):runtime_children(dict(runtime_effects=[dict(type_id=0,attributes={'unregistered_timer':3})]))
 def test_triggered_trap_memory_does_not_reveal_untriggered_traps(self):
  observer=self.observer();r=dict(id=504000000,data=12000000,kind=4,x_raw=512,y_raw=1024,level=1,revealed=False)
  self.assertFalse(any(n['kind']=='trap' for n in self.observe(observer,[r])['typed_entities']['entities']))
  r.update(revealed=True,trap_triggered=True,runtime_present=True)
  present=next(n for n in self.observe(observer,[r],1)['typed_entities']['entities'] if n['kind']=='trap')
  self.assertFalse(next(a for a in present['attributes'] if a['key']=='trap_spent')['raw_value'])
  gone=next(n for n in self.observe(observer,[],2)['typed_entities']['entities'] if n['kind']=='trap')
  attrs={a['key']:a['raw_value'] for a in gone['attributes']}
  self.assertTrue(attrs['trap_triggered']);self.assertTrue(attrs['trap_spent']);self.assertFalse(attrs['runtime_present'])
 def test_trap_removed_before_first_decision_is_retained(self):
  r=dict(id=504000000,data=12000000,kind=4,x_raw=512,y_raw=1024,level=1,revealed=True,trap_triggered=True,runtime_present=False,trap_spent=True)
  n=next(n for n in self.observe(self.observer(),[r])['typed_entities']['entities'] if n['kind']=='trap')
  self.assertTrue(next(a for a in n['attributes'] if a['key']=='trap_spent')['raw_value'])
  r['runtime_present']=True
  n=next(n for n in self.observe(self.observer(),[r])['typed_entities']['entities'] if n['kind']=='trap')
  self.assertTrue(next(a for a in n['attributes'] if a['key']=='trap_spent')['raw_value'])
 def test_timer_changes_reach_ipc_and_invalidate_content_cache(self):
  torch.set_num_threads(1);torch.manual_seed(7);encoder=RecursiveSetEncoder(width=32,heads=4,feedforward=64).eval()
  def obs(ms):
   root=node(26000002,'effect',attributes=[attr('effect_remaining_ms',ms)])
   return dict(protocol='coc-unified-attack-v3',phase='battle',typed_entities=dict(entities=[root],resources=[],operations=[],context=node(kind='context'),registry_hash=registry_manifest()['sha256']),legal_actions=[])
  a,b=obs(1000),obs(900);pa,pb=[restore(prepare(o,{},wire=True),{}) for o in (a,b)]
  self.assertEqual(typed_json(a['typed_entities']['entities']),typed_json(pa['typed_entities']['entities']))
  with torch.no_grad():
   va=encoder.encode_typed(pa['typed_entities']['entities']);vb=encoder.encode_typed(pb['typed_entities']['entities'])
   self.assertFalse(torch.allclose(va,vb));torch.testing.assert_close(va,encoder.encode_typed(pa['typed_entities']['entities']),atol=0,rtol=0)
  encoder.encode_typed(pb['typed_entities']['entities']).square().sum().backward()
  self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in encoder.parameters()))
 def test_attack_targets_resolve_visible_content_without_ids_or_cycles(self):
  a=dict(id=501000111,data=4000000,kind=1,x_raw=512,y_raw=1024,level=1,team=0,attack_targets=[dict(id=501000222,data=4000001,slot=2),dict(id=504000000,data=12000000)])
  b=dict(id=501000222,data=4000001,kind=1,x_raw=1024,y_raw=1024,level=1,team=1,attack_targets=[dict(id=501000111,data=4000000)])
  hidden=dict(id=504000000,data=12000000,kind=4,x_raw=512,y_raw=1024,level=1,revealed=False)
  out=self.observe(self.observer(),[a,b,hidden])
  n=next(n for n in out['typed_entities']['entities'] if n['type_id']==4000000)
  targets=[c for c in n['configuration'] if c['role']=='attack_target']
  self.assertEqual(len(targets),1);self.assertEqual(targets[0]['type_id'],4000001)
  self.assertEqual(next(a for a in targets[0]['attributes'] if a['key']=='attack_slot')['raw_value'],2)
  self.assertEqual(targets[0]['configuration'],[])
  encoded=repr(typed_json([n]));self.assertNotIn('501000111',encoded);self.assertNotIn('501000222',encoded)

if __name__=='__main__':unittest.main()
