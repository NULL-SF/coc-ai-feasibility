"""Falsification control: can the existing decoder learn under matched fitting?

Same cached native states, frozen shared field encoder, LR and fitting budget as
the sequence-head probe. No extra parameters or decision-state memory.
"""
import copy,json,pickle,time,math
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.probe_real_layout_learning import OUT
from tools.probe_resource_sequence_learning import cache
class Decoder(nn.Module):
 def __init__(self,head):
  super().__init__()
  for name in ('resource_head','count_head','cell_query','cell_bias'):setattr(self,name,copy.deepcopy(getattr(head,name)))
 def forward(self,data):
  h=data['dynamic'][data['owners'],data['times']];n,rmax,_=data['encoded'].shape;joint=torch.cat((h[:,None,:].expand(-1,rmax,-1),data['encoded']),-1)
  r=self.resource_head(joint).squeeze(-1).masked_fill(~data['resource_mask'],-1e9);index=torch.arange(n,device=h.device);selected=joint[index,data['resource']];count=self.count_head(selected).masked_fill(~data['count_mask'],-1e9)
  cell=torch.einsum('nck,nc->nk',data['maps'],self.cell_query(selected))/math.sqrt(64)+(data['maps']*self.cell_bias.weight.reshape(1,64,1)).sum(1)+self.cell_bias.bias[0]
  return r,count,cell.masked_fill(~data['cell_mask'],-1e9)
class Actor:
 def __init__(self,model):self.model=model;self.device=model.device;self.greedy=False
 def act_batch(self,observations,hiddens=None,*,generators=None,greedy=False):return self.model.act_batch(observations,hiddens,greedy=self.greedy,generators=generators)
def main():
 torch.set_num_threads(1);selected=pickle.load((OUT/'teachers.pkl').open('rb'));data=cache(selected,'cuda:4');source=torch.load(OUT/'continued-full.pt',map_location='cpu',weights_only=False);base=SharedSpatialPolicy().to('cuda:4');base.load_state_dict(source['model']);decoder=Decoder(base.combat).to('cuda:4');optimizer=torch.optim.Adam(decoder.parameters(),lr=1e-3);curve=[];began=time.monotonic()
 for epoch in range(1501):
  r,c,xy=decoder(data);rl=F.cross_entropy(r,data['resource'],reduction='none');cl=F.cross_entropy(c,data['count'],reduction='none');xl=F.cross_entropy(xy,data['cell'],reduction='none')*data['spatial'];loss=(rl+cl+xl).mean()
  if epoch%50==0:
   row=dict(epoch=epoch,nll=float(loss.detach()),resource_nll=float(rl.mean().detach()),resource_accuracy=float((r.argmax(1)==data['resource']).float().mean()),seconds=time.monotonic()-began);curve.append(row);(OUT/'existing-head-curve.json').write_text(json.dumps(curve,indent=2));print(json.dumps(row),flush=True)
  if epoch==1500 or (epoch>=500 and float(loss.detach())<.05):break
  optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(decoder.parameters(),1.);optimizer.step()
 for name in ('resource_head','count_head','cell_query','cell_bias'):getattr(base.combat,name).load_state_dict(getattr(decoder,name).state_dict())
 torch.save(dict(model=base.cpu().state_dict(),epochs=epoch),OUT/'existing-head-fit.pt');model=SharedSpatialPolicy().to('cuda:0');model.load_state_dict(torch.load(OUT/'existing-head-fit.pt',map_location='cpu',weights_only=False)['model']);actor=Actor(model.combat);rows=[]
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pool=stack.enter_context(ProcessRollouts(actor,env,workers=8,packed_observations=True,max_batch=32,wait_seconds=.003))
  for mode in ('greedy','sampled'):
   actor.greedy=mode=='greedy';jobs=[]
   for record in selected:
    case=record['case']
    for split in ('train','heldout'):
     for repeat in range(1 if mode=='greedy' else 4):
      rng=torch.Generator(device='cuda:0').manual_seed(case['th']*10000+100+repeat).get_state();future=pool.submit(case['scenario'] if split=='train' else case['heldout_scenario'],case['profile'],case['plan'],version=0,layout_id=case['train_id'] if split=='train' else case['heldout_id'],label='existing-head-matched-control',inference_rng_state=rng);jobs.append((case,split,repeat,future))
   for case,split,repeat,future in jobs:
    e,_=future.result();row=dict(model='existing-head',action_mode=mode,split=split,th=case['th'],repeat=repeat,**{k:e[k] for k in ('layout_id','stars','damage','remaining','score','rejected_commands')});rows.append(row);(OUT/'existing-head-evaluation.json').write_text(json.dumps(rows,indent=2));print('eval',json.dumps(row),flush=True)
 summary=[]
 for mode in ('greedy','sampled'):
  for split in ('train','heldout'):
   rr=[r for r in rows if r['action_mode']==mode and r['split']==split];summary.append(dict(model='existing-head',action_mode=mode,split=split,cases=len(rr),stars=float(np.mean([r['stars'] for r in rr])),damage=float(np.mean([r['damage'] for r in rr])),three_star_rate=float(np.mean([r['stars']==3 for r in rr]))))
 (OUT/'existing-head-summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
