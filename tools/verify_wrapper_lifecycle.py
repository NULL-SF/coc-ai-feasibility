"""Pair original gameplay through old and parent-bound Bionic launch wrappers."""
import hashlib,json,random,time
from pathlib import Path
import torch
import tools.host_bionic_service as module
from coc_battle import HeadlessBattle
from tools.verify_idle_batching import Capture,clean
from training.layout_tasks import task_from_record
from training.layout_exploration import random_full_plan
from training.layout_rollout import episode
from training.spatial_models import SharedSpatialPolicy

def main():
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
    root=Path('runs/layout-exploration-20261116');catalog=json.loads((root/'catalog.json').read_text())
    row=next(r for r in catalog['eligible'] if r['split']=='validation' and r['entry']['townhall']==14)
    scenario,profile=task_from_record(row,97014);plan=random_full_plan(scenario,profile,random.Random(97014))
    model=SharedSpatialPolicy(recurrent=False).cuda();checkpoint=root/'ff-mc/latest.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
    original=module.command;results=[]
    for name in ('host_component','host_component-parent-death'):
        binary=Path('android-runtime/host-bionic')/name
        def command(*args,**kwargs):
            kwargs['component_binary']=binary.resolve();return original(*args,**kwargs)
        module.command=command
        try:
            with module.HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
                torch.manual_seed(97014);capture=Capture(model.combat)
                result,steps=episode(env,scenario,profile,plan,capture,version=state['version'],layout_id=row['entry']['id'],label='wrapper-lifecycle-audit')
                results.append((result,steps,capture.observations))
        finally:module.command=original
    a,b=results
    assert a[2]==b[2]
    assert clean(a[0]['journal'])==clean(b[0]['journal'])
    assert clean(a[0]['outcome'])==clean(b[0]['outcome'])
    assert [s['ticks'] for s in a[1]]==[s['ticks'] for s in b[1]]
    assert a[0]['rejected_commands']==b[0]['rejected_commands']==0
    result=dict(passed=True,timestamp=time.time(),identical_observations=len(a[2]),identical_commands=True,identical_native_outcome=True,
        identical_return_intervals=True,layout_id=row['entry']['id'],model_version=state['version'],
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),outcome=clean(b[0]['outcome']))
    (root/'wrapper-lifecycle-gameplay-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
