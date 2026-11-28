"""Real multi-worker v3 batches and four-pass two-physical-GPU training."""
import json
import argparse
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
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(ROOT/'runs/network-v3-efficiency-20261123'));args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(91)
    model=UnifiedV3Policy().to('cuda:2');scenario,profile=make_task(budget=6)
    began=time.monotonic();shapes=[]
    hook=model.backbone.encoder.register_forward_pre_hook(lambda module,args:shapes.append(int(args[0].shape[0])))
    with UnifiedProcessRollouts(model,workers=4,max_batch=4) as pool:
        futures=[pool.submit_episode(scenario,profile,version=0,layout_id='v3-efficiency-native',seed=91+i) for i in range(4)]
        episodes=[pool.episode_result(f) for f in futures];sampling=pool.stats()
    hook.remove()
    assert max(shapes)>1,shapes
    assert all(e['outcome']['ended'] and e['rejected_commands']==0 for e in episodes)
    learner=UnifiedGRPOLearner(model,epochs=4,window=256,devices=['cuda:2','cuda:3'],target_kl=None)
    learner.normalize_groups(episodes,4);stats=learner.update(episodes)
    assert stats['optimizer_steps']==4 and stats['initial_replay_error']<1e-3
    for cache in stats['training_input_cache']:
        assert sum(cache[k]['pack_hits'] for k in ('entity','resource','global'))>0,cache
        assert sum(cache[k]['tensor_hits'] for k in ('entity','resource','global'))>0,cache
    learner.save(out/'pipeline.pt',run_manifest={'scope':'efficiency integration; not validation quality'})
    learner.load(out/'pipeline.pt')
    report=dict(passed=True,seconds=time.monotonic()-began,devices=['cuda:2','cuda:3'],workers=4,
                scope='four autonomous synthetic episodes; real centralized batches, original native engine, four PPO epochs and two physical GPU shards; no training quality claim',
                real_forward_batch_sizes=shapes,sampling=sampling,training=stats,
                episodes=[{k:v for k,v in e.items() if k!='steps'} for e in episodes])
    (out/'pipeline.json').write_text(json.dumps(jsonable(report),indent=2)+'\n')
    print(json.dumps({k:v for k,v in jsonable(report).items() if k!='episodes'}),flush=True)

if __name__=='__main__':main()
