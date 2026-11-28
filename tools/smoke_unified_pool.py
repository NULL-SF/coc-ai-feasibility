import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from training.unified_policy import UnifiedAttackPolicy
from training.unified_process_rollout import UnifiedProcessRollouts
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile

def main():
 torch.set_num_threads(1);m=UnifiedAttackPolicy().to('cuda:2');s,_=make_task();p=permanent_attack_profile(18)
 with UnifiedProcessRollouts(m,workers=2,max_batch=2) as pool:
  fs=[pool.submit_episode(s,p,version=0,layout_id='smoke',seed=300+i) for i in range(2)]
  episodes=[pool.episode_result(f) for f in fs]
  print(json.dumps(dict(scores=[e['score'] for e in episodes],steps=[len(e['steps']) for e in episodes],stats=pool.stats())),flush=True)
  for e in episodes:
   for step in e['steps']:
    lp=m.evaluate_batch([step['observation']],[step['action']])[0]
    assert abs(float(lp.detach())-step['log_prob'])<1e-4
  torch.save(episodes,ROOT/'runs/unified-tick-v2-20261122/pool-episodes.pt')
if __name__=='__main__':main()
