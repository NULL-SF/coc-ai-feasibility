"""Check additional fitting before interpreting a capability ceiling."""
import json,pickle,torch
from pathlib import Path
from contextlib import ExitStack
from tools.probe_real_layout_learning import fit,OUT
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
class Actor:
 def __init__(self,model):self.model=model;self.device=model.device;self.greedy=False
 def act_batch(self,observations,hiddens=None,*,generators=None,greedy=False):return self.model.act_batch(observations,hiddens,greedy=self.greedy,generators=generators)
def main():
 torch.set_num_threads(1);selected=pickle.load((OUT/'teachers.pkl').open('rb'));state=torch.load(OUT/'full-backbone.pt',map_location='cpu',weights_only=False)
 (OUT/'continuation-protocol.json').write_text(json.dumps(dict(start='full-backbone.pt after 120 passes',additional_passes=240,total_passes=360,reason='Existing architecture improved but did not reliably reproduce reachable three-star strategies; test fitting duration before attributing ceiling to architecture.',changes='Same four TRAIN teachers and model structure, LR 1e-4; fresh Adam optimizer because initial diagnostic did not serialize optimizer state',promotion='Diagnostic only; heldout trajectories never used as teachers'),indent=2))
 fit(selected,state,'continued-full','cuda:3',epochs=240)
 model=SharedSpatialPolicy().to('cuda:0');model.load_state_dict(torch.load(OUT/'continued-full.pt',map_location='cpu',weights_only=False)['model']);actor=Actor(model.combat);rows=[]
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pool=stack.enter_context(ProcessRollouts(actor,env,workers=8,packed_observations=True,max_batch=32,wait_seconds=.003))
  for mode in ('sampled','greedy'):
   actor.greedy=mode=='greedy';jobs=[]
   for r in selected:
    c=r['case']
    for split in ('train','heldout'):
     for repeat in range(4 if mode=='sampled' else 1):
      rng=torch.Generator(device='cuda:0').manual_seed(c['th']*10000+100+repeat).get_state()
      f=pool.submit(c['scenario'] if split=='train' else c['heldout_scenario'],c['profile'],c['plan'],version=0,layout_id=c['train_id'] if split=='train' else c['heldout_id'],label='continued-fit-evaluation',inference_rng_state=rng)
      jobs.append((c,split,repeat,f))
   for c,split,repeat,f in jobs:
    e,_=f.result();r=dict(model='continued-full',mode=mode,split=split,th=c['th'],repeat=repeat,**{k:e[k] for k in ('layout_id','stars','damage','remaining','score')});rows.append(r);(OUT/'continued-evaluation.json').write_text(json.dumps(rows,indent=2));print('eval',json.dumps(r),flush=True)
 (OUT/'continued-complete.json').write_text(json.dumps(dict(complete=True,total_passes=360),indent=2))
if __name__=='__main__':main()
