"""Native full-episode sampling, exact replay and a real fresh GRPO update."""
import json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from training.unified_policy import UnifiedAttackPolicy
from training.unified_rollout import episode
from training.unified_learner import UnifiedGRPOLearner
from tools.host_bionic_service import HostBionicService


def main():
    torch.set_num_threads(1);torch.manual_seed(20261122)
    out=ROOT/'runs/unified-tick-v2-20261122';out.mkdir(exist_ok=True,parents=True)
    s,_=make_task();catalog=json.loads((ROOT/'runs/full-attack-coverage-20261122/catalog-permanent.json').read_text());task=next(x for x in catalog['eligible'] if x['entry']['townhall']==18 and x['split']=='train');s=task['scenario'];p=permanent_attack_profile(18);model=UnifiedAttackPolicy().to('cuda:2');learner=UnifiedGRPOLearner(model,epochs=1);results=[]
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        for i in range(2):
            e=episode(env,s,p,model,layout_id='native-smoke');results.append(e)
            print(json.dumps(dict(episode=i,score=e['score'],decisions=len(e['steps']),plan=e['plan'])),flush=True)
    diagnostics=learner.normalize_groups(results,2);report=learner.update(results)
    assert report['initial_replay_error']<1e-5,report
    assert report['optimizer_steps']==1 and report['gradient_norm']>0,report
    assert diagnostics[0]['std']>0,diagnostics
    learner.save(out/'smoke-checkpoint.pt');learner.load(out/'smoke-checkpoint.pt')
    report.update(passed=True,architecture=model.checkpoint_manifest(),parameters=model.parameter_counts(),groups=diagnostics,
                  episodes=[{k:e[k] for k in ('score','stars','damage','plan','journal','wall_seconds')} for e in results])
    (out/'training-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('episodes','architecture')}),flush=True)


if __name__=='__main__':main()
