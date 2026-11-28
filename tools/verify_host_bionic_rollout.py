"""Compare all policy observations and command chronology on actual mixed layouts."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import json,random,time
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from training.layout_tasks import task_from_record
from training.layout_exploration import random_full_plan
from training.layout_rollout import episode
from training.spatial_models import SharedSpatialPolicy
from tools.host_bionic_service import HostBionicService
from tools.verify_idle_batching import Capture,clean

def main():
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    root=Path('runs/layout-exploration-20261116');catalog=json.loads((root/'catalog.json').read_text())
    model=SharedSpatialPolicy(recurrent=False).cuda();state=torch.load(root/'ff-mc/latest.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
    with ExitStack() as stack:
        service=stack.enter_context(HostBionicService())
        envs=[stack.enter_context(HeadlessBattle(policy_observer=True,reuse_runtime=True, backend='android')),
            stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True))]
        item=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==5)
        s,p=task_from_record(item,38000);plan=random_full_plan(s,p,random.Random(38000))
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures=[executor.submit(env.reset,s,attack_options=p,army_plan=plan) for env in envs]
            for future in futures:future.result()
        reports=[]
        for th in (5,14,18):
            item=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th)
            s,p=task_from_record(item,38400+th);plan=random_full_plan(s,p,random.Random(38400+th));runs=[]
            for env in envs:
                torch.manual_seed(2340+th);capture=Capture(model.combat)
                result,steps=episode(env,s,p,plan,capture,version=state['version'],layout_id=item['entry']['id'],label='host-bionic-audit')
                runs.append((result,steps,capture.observations))
            a,b=runs
            assert a[2]==b[2],f'Actor input mismatch TH{th}'
            assert clean(a[0]['outcome'])==clean(b[0]['outcome']),f'Native outcome mismatch TH{th}'
            assert clean(a[0]['journal'])==clean(b[0]['journal']),f'Commands or forced-wait chronology mismatch TH{th}'
            assert [x['ticks'] for x in a[1]]==[x['ticks'] for x in b[1]],f'Return intervals mismatch TH{th}'
            assert a[0]['rejected_commands']==b[0]['rejected_commands']==0
            report=dict(townhall=th,identical_actor_observations=len(a[2]),identical_commands=True,identical_outcome=True,
                android_seconds=a[0]['wall_seconds'],host_seconds=b[0]['wall_seconds'],speedup=a[0]['wall_seconds']/b[0]['wall_seconds'],
                outcome=b[0]['outcome'])
            reports.append(report);print(json.dumps(report),flush=True)
    audit=dict(passed=True,cases=reports,total_speedup=sum(r['android_seconds'] for r in reports)/sum(r['host_seconds'] for r in reports),
        scope='Original TH5/14/18 layouts, full legal synthetic same-TH armies; all actor input hashes, commands, terminal results and return intervals identical')
    (root/'host-bionic-rollout-audit.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':main()
