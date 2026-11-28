"""Short delivery integration check: saved model -> draft -> native battle -> replay/backward.
Uses a bounded synthetic fixture; does not start a training run or overwrite checkpoints.
"""
from pathlib import Path
import sys,argparse,json,time,os
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'releases/current'))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'runs/delivery-end-to-end.json');a=p.parse_args()
started=time.monotonic()
from policy import load_policy
import torch
torch.set_num_threads(1);torch.manual_seed(17)
model=load_policy('cpu')
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
from training.curriculum import make_task
from coc_battle.unified_draft import UnifiedDraft
from coc_battle.unified_battle import UnifiedBattle
scenario,profile=make_task();steps=[]
draft=UnifiedDraft(scenario,profile)
for _ in range(32):
 observation=draft.observation();action,lp,_,_=model.act(observation,greedy=True)
 draft.apply(observation,action);steps.append(dict(observation=observation,action=action,log_prob=lp))
 if draft.done:break
assert draft.done
with HostBionicService() as service:
 with HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True) as env:
  battle=UnifiedBattle(env,scenario,profile,draft.plan())
  for _ in range(4):
   if env.frame['ended']:break
   observation=battle.observation();action,lp,_,_=model.act(observation,greedy=True)
   battle.apply(observation,action);steps.append(dict(observation=observation,action=action,log_prob=lp))
  model_battle_decisions=battle.revision
  while not env.frame['ended']:
   assert env.frame['step']<16000,'Native termination budget exceeded'
   env.advance(min(240,16000-env.frame['step']),[],endpoint_only=True)
  outcome=env.battle_outcome()
obs=[x['observation'] for x in steps[:2]];actions=[x['action'] for x in steps[:2]]
logp,_,entropy=model.evaluate_batch(obs,actions)
delta=max(abs(float(x)-s['log_prob']) for x,s in zip(logp.detach(),steps[:2]))
assert delta<1e-4,delta
loss=-(logp.mean()+.003*entropy.mean());loss.backward()
grads=[p.grad for p in model.parameters() if p.grad is not None]
assert grads and all(torch.isfinite(x).all() for x in grads)
optimizer=torch.optim.Adam(model.parameters(),lr=1e-6);optimizer.step()
assert all(torch.isfinite(p).all() for p in model.parameters())
# Imported project files and all resource links must stay inside this restored tree.
escaped=[]
for module in list(sys.modules.values()):
 filename=getattr(module,'__file__',None)
 if filename and '/coc-ai-feasibility/' in str(filename) and not Path(filename).resolve().is_relative_to(ROOT):escaped.append(filename)
assert not escaped,escaped
report={'passed':True,'project_root':str(ROOT),'python':sys.executable,'seconds':time.monotonic()-started,'parameters':sum(p.numel() for p in model.parameters()),'fixture_max_ticks':16000,'model_battle_decisions':model_battle_decisions,'after_four_decisions':'Native engine advanced without further commands until terminal','episode_decisions':len(steps),'terminal_outcome':outcome,'sample_replay_max_abs_error':delta,'finite_backward_and_one_temporary_optimizer_step':True,'checkpoints_overwritten':False,'training_run_started':False,'original_worktree_imports':escaped,'scope':'CPU end-to-end on restored attachments; not a quality experiment, multi-GPU training benchmark or Android UI test'}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))
