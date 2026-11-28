import unittest
from copy import deepcopy
from unittest.mock import Mock,patch
import numpy as np
import torch
from training.unified_policy import UnifiedAttackPolicy,UnifiedPolicyConfig
from training.unified_transport import prepare,restore
from coc_battle.unified_draft import UnifiedDraft
from tools.verify_unified_native import choose
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from coc_battle.unified_actions import leaf,token,PROTOCOL

class UnifiedEfficiencyTests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1);torch.manual_seed(51);self.s,_=make_task();self.p=permanent_attack_profile(18)
  self.model=UnifiedAttackPolicy(UnifiedPolicyConfig(encoder_layers=1,decoder_layers=1))
 def observations(self):
  d=UnifiedDraft(self.s,self.p);a=d.observation();d.apply(a,choose(a,'select_hero',hero=28000001));b=d.observation()
  c=dict(b,phase='battle',context=dict(clock=8,remaining_seconds=180),command_budget=3)
  rep=next(t['node'] for x in a['legal_actions'] for t in x['choices'] if t['field']=='resource')
  mask=np.zeros((100,100),bool);mask[2,3:5]=True
  c['legal_actions']=[leaf('deploy_troop',[token('source','army'),token('resource',4000000,rep)],maximum=3,quantity=True,spatial=True,position_mask=mask,data=4000000),leaf('wait',maximum=8,quantity=True)]
  return [a,b,c]
 def test_batch_scalar_numeric_probability_and_gradients(self):
  obs=self.observations();actions=[self.model._single(o,greedy=True)[0] for o in obs]
  baseline=deepcopy(self.model)
  lp=torch.stack([baseline._single(o,a)[1] for o,a in zip(obs,actions)])
  packed=[restore(prepare(o,{},wire=True),{}) for o in obs]
  self.assertTrue(all(o['typed_entities']['numeric_nodes']==3 for o in packed))
  actual=self.model.evaluate_batch(packed,actions)[0];torch.testing.assert_close(actual,lp,atol=2e-5,rtol=2e-5)
  (-lp.sum()).backward();(-actual.sum()).backward()
  for p,q in zip(baseline.parameters(),self.model.parameters()):
   if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=3e-5,rtol=3e-4)
 def test_rng_is_independent_of_padding_and_numeric_transport(self):
  obs=self.observations();one=[self.model.act(o,generator=torch.Generator().manual_seed(100+i))[0] for i,o in enumerate(obs)]
  together=self.model.act_batch(obs,generators=[torch.Generator().manual_seed(100+i) for i in range(3)])
  self.assertEqual(one,[x[0] for x in together])
 def test_cache_is_raw_cleared_and_survives_optimizer_changes(self):
  obs=[prepare(x,{}) for x in self.observations()];actions=[self.model.act(o)[0] for o in obs]
  reference=deepcopy(self.model);o1=torch.optim.Adam(self.model.parameters(),lr=1e-5);o2=torch.optim.Adam(reference.parameters(),lr=1e-5)
  self.model.begin_training_inputs()
  try:
   for _ in range(2):
    for m,opt in ((self.model,o1),(reference,o2)):
     opt.zero_grad();lp=m.evaluate_batch(obs,actions)[0];(-lp.sum()).backward();opt.step()
   for p,q in zip(self.model.parameters(),reference.parameters()):torch.testing.assert_close(p,q,atol=2e-6,rtol=2e-5)
   self.assertTrue(all(not t.requires_grad and t.grad_fn is None for t in self.model._input_tensors.values()))
  finally:stats=self.model.end_training_inputs()
  self.assertGreater(stats['actor_cache_hits'],0);self.assertIsNone(self.model._input_tensors)
 def test_draft_never_requires_native_and_static_scout_built_once(self):
  d=UnifiedDraft(self.s,self.p)
  with patch.object(d.builder.observer,'build',wraps=d.builder.observer.build) as built:
   o=d.observation();d.apply(o,choose(o,'add_troop',resource=4000000,source='army'));d.observation()
   self.assertEqual(built.call_count,1)

 def test_native_factory_is_called_only_after_start_attack(self):
  from training.unified_rollout import episode
  seen=[]
  class ScriptActor:
   def act(inner,o,**kw):
    self.assertFalse(factory.called)
    op='add_troop' if not seen else 'start_attack';seen.append(op)
    return choose(o,op,**({'resource':4000000,'source':'army'} if op=='add_troop' else {})),0.,0.,None
  class Done(Exception):pass
  factory=Mock(side_effect=Done)
  with self.assertRaises(Done):episode(factory,self.s,self.p,ScriptActor())
  self.assertEqual(seen,['add_troop','start_attack']);factory.assert_called_once()

 def test_spell_and_troop_use_different_position_masks(self):
  from test_attack_configuration_input import fixture
  from coc_battle.unified_battle import UnifiedBattle
  from coc_battle.spatial import SpatialObserver
  from types import SimpleNamespace
  scenario,profile=fixture();scenario.update(policy_position_subdivisions=2,policy_native_positions=True,policy_input_encoding='typed-entities-v1')
  deployment=np.zeros((100,100),bool);deployment[0,0]=True
  native=dict(command_budget=10,step=8,battle_remaining_seconds=180,command_limiter={},observation_step=8,
              entities=[],donations=[],deployment_mask=[1]*2500,deployment_mask_half=deployment.reshape(-1).tolist())
  env=SimpleNamespace(frame=dict(step=8,ended=False,inventory=[],destruction=0),initial_scenario=scenario,policy_state=lambda:native)
  battle=UnifiedBattle.__new__(UnifiedBattle);battle.env=env;battle.observer=SpatialObserver(scenario,profile);battle.plan={};battle.revision=0;battle.maximum_wait=2048
  o=battle.observation();spell=next(x for x in o['legal_actions'] if x['choices'][0]['value']=='cast_spell');troop=next(x for x in o['legal_actions'] if x['choices'][0]['value']=='deploy_troop')
  self.assertEqual(spell['position_mask'].sum(),10000);self.assertEqual(troop['position_mask'].sum(),1)
  battle.tick_unit=8
  wait=next(x for x in battle.observation()['legal_actions'] if x['choices'][0]['value']=='wait')
  self.assertEqual(wait['maximum'],9)
  self.assertEqual(wait['execution']['wait_durations'],[8,16,32,64,128,256,512,1024,2048])
  env.initial_scenario['max_steps']=28
  wait=next(x for x in battle.observation()['legal_actions'] if x['choices'][0]['value']=='wait')
  self.assertEqual(wait['execution']['wait_durations'],[8,16])

if __name__=='__main__':unittest.main()
