"""Bounded delivery acceptance: two native rollout workers, two GPU learners, save/reload.
Uses a small fixture, four PPO updates, and disposable outputs. No quality search.
"""
from pathlib import Path
import sys,argparse,json,time,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'releases/current'))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'runs/delivery-gpu-check');p.add_argument('--devices',nargs='+',default=['cuda:0','cuda:1']);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False)
 import torch
 from policy import load_policy
 from training.unified_learner import UnifiedGRPOLearner
 from training.unified_process_rollout import UnifiedProcessRollouts
 from training.curriculum import make_task
 torch.set_num_threads(1);torch.manual_seed(17);began=time.monotonic()
 checkpoint=ROOT/'releases/current/checkpoints/policy.pt';original_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
 model=load_policy(a.devices[0]);learner=UnifiedGRPOLearner(model,devices=a.devices,epochs=4,target_kl=None,window=256,microbatch_limits={d:32 for d in a.devices})
 cp=learner.load(checkpoint);before=learner.total_optimizer_steps;version=learner.version
 try:
  with UnifiedProcessRollouts(model,workers=2,max_batch=32,wait_seconds=.003) as pool:
   scenario,profile=make_task()
   futures=[pool.submit_episode(scenario,profile,version=version,layout_id='delivery-fixture',seed=17+i) for i in range(2)]
   batch=[pool.episode_result(f,timeout=600) for f in futures];sampling=pool.stats()
   learner.normalize_groups(batch,2)
   stats=learner.update(batch)
  assert learner.total_optimizer_steps==before+4
  target=a.output/'acceptance-checkpoint.pt';learner.save(target,run_manifest=cp.get('run_manifest'))
  saved=torch.load(target,map_location='cpu',weights_only=False)
  assert saved['total_optimizer_steps']==before+4 and saved['version']==version+1
  restored=load_policy('cpu',checkpoint=target)
  assert all(torch.equal(v.detach().cpu(),saved['model'][k]) for k,v in restored.state_dict().items())
  assert all(torch.isfinite(v).all() for v in saved['model'].values() if v.is_floating_point())
  assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==original_sha
  result={'passed':True,'seconds':time.monotonic()-began,'devices':a.devices,'episodes':len(batch),'decisions':[len(e['steps']) for e in batch],'native_terminal':[e['outcome']['ended'] for e in batch],'sampling':sampling,'optimizer_steps_before':before,'optimizer_steps_after':learner.total_optimizer_steps,'checkpoint_reload_exact':True,'delivery_checkpoint_unchanged':True,'stats':stats,'scope':'Bounded rollout/update/save/reload acceptance, not long-run convergence or quality validation'}
  (a.output/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False),flush=True)
 finally:learner.close()
if __name__=='__main__':main()
