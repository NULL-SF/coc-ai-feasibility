"""Run original-engine parallel joint rollouts, PPO, and checkpoint round trip."""
import json,random,time,argparse
from contextlib import ExitStack
from tools.host_bionic_service import HostBionicService
from pathlib import Path
import torch
from coc_battle import HeadlessBattle,validate_army_plan
from training.layout_tasks import task_from_record
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import sample_plan,sample_plans
from training.shared_learner import SharedPPOLearner
from training.parallel_rollout import ParallelRollouts
from training.process_rollout import ProcessRollouts

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--backend',choices=['android','host-bionic'],default='android');parser.add_argument('--processes',action='store_true');parser.add_argument('--recurrent',action='store_true');parser.add_argument('--batched-draft',action='store_true');parser.add_argument('--cached-features',action='store_true');a=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(39);torch.backends.cudnn.allow_tf32=False
    root=Path('runs/layout-exploration-20261116');catalog=json.loads((root/'catalog.json').read_text())
    model=SharedSpatialPolicy(recurrent=a.recurrent).cuda();learner=SharedPPOLearner(model,epochs=1)
    planned=[]
    for i,th in enumerate((6,10,14,18)):
        item=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th)
        s,p=task_from_record(item,49000+i)
        plan,ds=(None,None) if a.batched_draft else sample_plan(model.draft,s,p)
        planned.append((s,p,plan,ds,item['entry']['id']))
    if a.batched_draft:
        outputs=sample_plans(model.draft,[(s,p) for s,p,_,_,_ in planned],cache_features=a.cached_features)
        planned=[(s,p,plan,ds,ident) for (s,p,_,_,ident),(plan,ds) in zip(planned,outputs)]
    for s,p,plan,ds,ident in planned:validate_army_plan(plan,p)
    began=time.monotonic()
    with ExitStack() as stack:
        service=stack.enter_context(HostBionicService()) if a.backend=='host-bionic' else None
        env=stack.enter_context(HeadlessBattle(backend=a.backend,host_service=service,policy_observer=True,reuse_runtime=True))
        with (ProcessRollouts if a.processes else ParallelRollouts)(model.combat,env,workers=4,wait_seconds=.003) as pool:
            futures=[pool.submit(s,p,plan,version=0,layout_id=ident,label='parallel-training-audit') for s,p,plan,ds,ident in planned]
            entries=[];outcomes=[]
            for (s,p,plan,ds,ident),future in zip(planned,futures):
                e,cs=future.result();assert e['rejected_commands']==0,e
                ds[-1]['reward']=e['score'];entries.append(dict(version=0,draft=ds,combat=cs));outcomes.append({k:e[k] for k in ('layout_id','stars','damage','rejected_commands','decisions')})
            sampler=pool.actor.stats()
            # No environment or inference request remains while weights change.
            update_began=time.monotonic();update=learner.update(entries);update_seconds=time.monotonic()-update_began
            assert all(update['parameter_deltas'][key]>0 for key in ('backbone','draft','combat')),update
            assert sampler['max_inference_batch']>1,sampler
            audit=root/'parallel-training-checkpoint.pt'
            torch.save(dict(model=model.state_dict(),optimizer=learner.optimizer.state_dict(),version=learner.version),audit)
            loaded=SharedSpatialPolicy(recurrent=a.recurrent).cuda();loaded.load_state_dict(torch.load(audit,weights_only=False)['model'])
            assert all(torch.equal(a,b) for a,b in zip(model.parameters(),loaded.parameters()))
    result=dict(passed=True,physical_battles=4,workers=4,wall_seconds=time.monotonic()-began,
        update_seconds=update_seconds,update=update,sampler=sampler,outcomes=outcomes,checkpoint_round_trip=True)
    (root/('cached-features-training-audit.json' if a.cached_features else 'batched-draft-training-audit.json' if a.batched_draft else 'host-process-training-audit.json' if a.processes else 'parallel-training-audit.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
