"""Two autonomous original-engine episodes through real v3 IPC and PPO replay."""
import json
from pathlib import Path
import sys
import time
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.curriculum import make_task
from training.unified_v3_policy import UnifiedV3Policy
from training.unified_process_rollout import UnifiedProcessRollouts
from training.unified_learner import UnifiedGRPOLearner
from training.spatial_rollout import jsonable


def main():
    out=ROOT/'runs/network-v3-audit-20261123';out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(91);model=UnifiedV3Policy().to('cuda:2')
    scenario,profile=make_task(budget=6)
    began=time.monotonic()
    with UnifiedProcessRollouts(model,workers=1,max_batch=1) as pool:
        futures=[pool.submit_episode(scenario,profile,version=0,layout_id='synthetic-v3-ipc-smoke',seed=91+i) for i in range(2)]
        episodes=[pool.episode_result(f) for f in futures]
        stats=pool.stats()
    learner=UnifiedGRPOLearner(model,epochs=1,window=1,target_kl=None)
    learner.normalize_groups(episodes,2);update=learner.update(episodes)
    assert update['optimizer_steps']==1 and update['initial_replay_error']<1e-3
    assert all(e['outcome']['ended'] and e['rejected_commands']==0 for e in episodes)
    learner.save(out/'autonomous-smoke.pt',run_manifest={'scope':'synthetic integration only, not validation quality'})
    report=dict(passed=True,seconds=time.monotonic()-began,update=update,sampling=stats,
                scope='two fully autonomous synthetic episodes; actual IPC + terminal native outcomes + optimizer; not validation performance',
                episodes=[{k:v for k,v in e.items() if k!='steps'} for e in episodes])
    (out/'autonomous-pool.json').write_text(json.dumps(jsonable(report),indent=2)+'\n');print(json.dumps(jsonable(report)),flush=True)

if __name__=='__main__':main()
