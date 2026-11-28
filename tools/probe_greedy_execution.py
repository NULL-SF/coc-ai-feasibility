"""Does deterministic action selection recover learned native trajectories?"""
from pathlib import Path
from contextlib import ExitStack
import pickle,json,torch
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
OUT=Path('runs/strategy-diagnosis-20261119/real-layout-fit')
class GreedyActor:
 def __init__(self,model):self.model=model;self.device=model.device
 def act_batch(self,observations,hiddens=None,**kwargs):return self.model.act_batch(observations,hiddens,greedy=True)
def main():
 torch.set_num_threads(1);selected=pickle.load((OUT/'teachers.pkl').open('rb'));base=torch.load('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt',map_location='cpu',weights_only=False);rows=[]
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));jobs=[]
  for name in ('initial','frozen-backbone','full-backbone'):
   m=SharedSpatialPolicy().to('cuda:0');m.load_state_dict(base['model'] if name=='initial' else torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=False)['model'])
   pool=stack.enter_context(ProcessRollouts(GreedyActor(m.combat),env,workers=4,packed_observations=True,max_batch=32,wait_seconds=.003))
   for r in selected:
    c=r['case']
    for split in ('train','heldout'):
     f=pool.submit(c['scenario'] if split=='train' else c['heldout_scenario'],c['profile'],c['plan'],version=0,layout_id=c['train_id'] if split=='train' else c['heldout_id'],label='greedy-diagnostic')
     jobs.append((name,c,split,f))
  for name,c,split,f in jobs:
   e,_=f.result();r=dict(model=name,split=split,th=c['th'],**{k:e[k] for k in ('stars','damage','remaining','score','layout_id')});rows.append(r);print(json.dumps(r),flush=True)
   (OUT/'greedy-evaluation.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
