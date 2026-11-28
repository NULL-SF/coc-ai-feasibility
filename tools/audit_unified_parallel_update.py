"""Replay full native 32-case collection with four concurrent learner GPUs."""
import json
from pathlib import Path
import torch
from training.unified_policy import UnifiedAttackPolicy,UnifiedPolicyConfig
from training.unified_learner import UnifiedGRPOLearner

def main():
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 out=Path('runs/unified-tick-v2-20261122');saved=torch.load('runs/unified-tick-v2-20261122/cli-smoke/latest.pt',map_location='cpu',weights_only=False)
 model=UnifiedAttackPolicy(UnifiedPolicyConfig(**saved['manifest']['architecture'])).to('cuda:0');model.load_state_dict(saved['model'])
 learner=UnifiedGRPOLearner(model,devices=['cuda:0','cuda:1','cuda:3','cuda:4'],epochs=4,window=64)
 episodes=torch.load(out/'inference-benchmark.episodes.pt',map_location='cpu',weights_only=False)
 groups=learner.normalize_groups(episodes,8);report=learner.update(episodes)
 assert report['initial_replay_error']<1e-3 and report['gradient_norm']>0 and report['optimizer_steps']>0,report
 report.update(passed=True,episodes=len(episodes),decisions=sum(len(e['steps']) for e in episodes),devices=[str(m.device) for m in learner.replicas],groups=groups)
 (out/'parallel-update.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
