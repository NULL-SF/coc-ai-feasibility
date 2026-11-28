"""Paired original-engine verification of batched forced waits and readiness."""
import hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from coc_battle import HeadlessBattle
from training.layout_tasks import task_from_record
from training.layout_exploration import random_full_plan
from training.layout_rollout import episode
from training.spatial_models import SharedSpatialPolicy

class Capture:
    def __init__(self,model):self.model=model;self.observations=[]
    def act(self,obs,hidden=None):
        raw=json.dumps(obs,sort_keys=True,separators=(',',':'),default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()).encode()
        self.observations.append(hashlib.sha256(raw).hexdigest());return self.model.act(obs,hidden)

def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items() if k!='pointer'}
    if isinstance(value,list):return [clean(v) for v in value]
    return value

def main():
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    root=Path('runs/layout-exploration-20261116');catalog=json.loads((root/'catalog.json').read_text());model=SharedSpatialPolicy(recurrent=False).cuda()
    state=torch.load(root/'ff-mc/latest.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model']);reports=[]
    with HeadlessBattle(policy_observer=True,reuse_runtime=True,max_resident_episodes=96, backend='android') as env:
        # Exclude the one-time original startup wait from paired measurements.
        s,p=task_from_record(next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==5),38000)
        env.reset(s,attack_options=p,army_plan=random_full_plan(s,p,random.Random(38000)))
        for th in (5,14,18):
            item=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==th)
            s,p=task_from_record(item,38100+th);plan=random_full_plan(s,p,random.Random(38100+th));runs=[]
            for batched in (False,True):
                torch.manual_seed(2200+th);capture=Capture(model.combat)
                result,steps=episode(env,s,p,plan,capture,version=state['version'],layout_id=item['entry']['id'],label='idle-batch-audit',batch_idle=batched)
                runs.append((result,steps,capture.observations))
            a,b=runs
            assert a[2]==b[2],f'Actor observations changed at TH{th}'
            assert clean(a[0]['outcome'])==clean(b[0]['outcome']),f'Native outcome changed at TH{th}'
            assert clean(a[0]['journal'])==clean(b[0]['journal']),f'Command/wait chronology changed at TH{th}'
            assert [s['ticks'] for s in a[1]]==[s['ticks'] for s in b[1]],f'Return intervals changed at TH{th}'
            assert a[0]['rejected_commands']==b[0]['rejected_commands']==0
            report=dict(townhall=th,identical_actor_observations=len(a[2]),identical_outcome=True,identical_journal=True,
                identical_return_intervals=True,reference_seconds=a[0]['wall_seconds'],batched_seconds=b[0]['wall_seconds'],
                speedup=a[0]['wall_seconds']/b[0]['wall_seconds'],forced_intervals=b[0]['idle_intervals'],
                batch_calls=b[0]['timing_calls'].get('idle_batch',0),outcome=b[0]['outcome'])
            reports.append(report);print(json.dumps(report),flush=True)
    audit=dict(passed=True,identical_actor_inputs=True,identical_outcomes=True,cases=reports,
        total_speedup=sum(r['reference_seconds'] for r in reports)/sum(r['batched_seconds'] for r in reports))
    (root/'idle-batch-audit.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':main()
