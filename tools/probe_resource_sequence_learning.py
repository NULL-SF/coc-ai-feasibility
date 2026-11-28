"""Test coherent decision history against same-size dynamic-only controller."""
import json,pickle,time,math
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from training.spatial_models import SharedSpatialPolicy
from training.resource_sequence import ResourceSequenceHead,ResourceSequenceActor,action_token,TOKEN_SIZE
from training.process_rollout import ProcessRollouts
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.probe_real_layout_learning import OUT


def cache(teachers,device,source_path=None):
 source=torch.load(source_path or OUT/'continued-full.pt',map_location='cpu',weights_only=False);model=SharedSpatialPolicy().to(device);model.load_state_dict(source['model']);head=model.combat
 lengths=[len(r['steps']) for r in teachers];maximum=max(lengths);batch=len(teachers);dynamics=torch.zeros(batch,maximum,256,device=device);initials=torch.zeros_like(dynamics);previous=torch.zeros(batch,maximum,TOKEN_SIZE,device=device);owners=[];times=[];records=[]
 with torch.no_grad():
  for owner,row in enumerate(teachers):
   hidden=None;token=torch.zeros(1,TOKEN_SIZE,device=device);initial=None
   for tick,s in enumerate(row['steps']):
    obs=s['observation'];action=s['action'];fused,maps=model.backbone(obs)
    if initial is None:initial=fused
    resource,value,hidden,aux=head.distributions(obs,hidden,encoded=(fused,maps));ri=action['resource'];cell,count=head.conditional(obs,ri,aux);r=obs['resources'][ri]
    dynamics[owner,tick]=hidden[0];initials[owner,tick]=initial[0];previous[owner,tick]=token[0];owners.append(owner);times.append(tick)
    records.append(dict(resources=resource.logits,encoded=aux[1][:,256:],count=count.logits,count_mask=head._tensor(r['count_mask'],torch.bool),cell=cell.logits if cell is not None else maps.new_zeros(2304),cell_mask=head._tensor(r['position_mask'],torch.bool).flatten() if cell is not None else torch.ones(2304,device=device,dtype=torch.bool),spatial=cell is not None,maps=maps[0].flatten(1),ri=ri,ci=action['count_index'],xy=action.get('cell',0)))
    token=action_token(head,obs,action)
 n=len(records);rmax=max(len(r['resources']) for r in records);rlogits=torch.full((n,rmax),-1e9,device=device);encoded=torch.zeros(n,rmax,128,device=device);rmask=torch.zeros(n,rmax,device=device,dtype=torch.bool)
 for i,r in enumerate(records):
  width=len(r['resources']);rlogits[i,:width]=r['resources'];encoded[i,:width]=r['encoded'];rmask[i,:width]=True
 data=dict(dynamic=dynamics,initial=initials,previous=previous,owners=torch.tensor(owners,device=device),times=torch.tensor(times,device=device),base_resource=rlogits,encoded=encoded,resource_mask=rmask,base_count=torch.stack([r['count'] for r in records]),count_mask=torch.stack([r['count_mask'] for r in records]),base_cell=torch.stack([r['cell'] for r in records]),cell_mask=torch.stack([r['cell_mask'] for r in records]),maps=torch.stack([r['maps'] for r in records]),spatial=torch.tensor([r['spatial'] for r in records],device=device),resource=torch.tensor([r['ri'] for r in records],device=device),count=torch.tensor([r['ci'] for r in records],device=device),cell=torch.tensor([r['xy'] for r in records],device=device))
 del model
 return data


def outputs(model,data):
 sequence=model.inputs(data['dynamic'],data['initial'],data['previous']);hidden,_=model.memory(sequence);h=hidden[data['owners'],data['times']];n=len(h);index=torch.arange(n,device=h.device)
 resource=(data['base_resource']+(data['encoded']*model.resource_query(h)[:,None,:]).sum(-1)/math.sqrt(128)).masked_fill(~data['resource_mask'],-1e9)
 selected=data['encoded'][index,data['resource']];count=(data['base_count']+model.count_delta(torch.cat((h,selected),1))).masked_fill(~data['count_mask'],-1e9)
 cell=(data['base_cell']+torch.einsum('nck,nc->nk',data['maps'],model.cell_query_delta(h))/math.sqrt(64)).masked_fill(~data['cell_mask'],-1e9)
 return resource,count,cell


def fit(mode,device,teachers):
 torch.set_num_threads(1);data=cache(teachers,device);torch.manual_seed(17);model=ResourceSequenceHead(mode).to(device);optimizer=torch.optim.Adam(model.parameters(),lr=1e-3);curve=[];began=time.monotonic()
 for epoch in range(1501):
  r,c,xy=outputs(model,data);resource=F.cross_entropy(r,data['resource'],reduction='none');count=F.cross_entropy(c,data['count'],reduction='none');cell=F.cross_entropy(xy,data['cell'],reduction='none')*data['spatial'];loss=(resource+count+cell).mean()
  if epoch%50==0:
   record=dict(epoch=epoch,nll=float(loss.detach()),resource_nll=float(resource.mean().detach()),cell_nll=float(cell.mean().detach()),resource_accuracy=float((r.argmax(1)==data['resource']).float().mean()),count_accuracy=float((c.argmax(1)==data['count']).float().mean()),seconds=time.monotonic()-began);curve.append(record);(OUT/('sequence-'+mode+'-curve.json')).write_text(json.dumps(curve,indent=2));print(mode,json.dumps(record),flush=True)
  if epoch==1500 or (epoch>=500 and float(loss.detach())<.05):break
  optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
 torch.save(dict(model=model.cpu().state_dict(),mode=mode,epochs=epoch),OUT/('sequence-'+mode+'.pt'))


def evaluate(teachers):
 results=[]
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));actors={};pools={}
  for mode in ('dynamic-only','plan-context'):
   base=SharedSpatialPolicy().to('cuda:0');base.load_state_dict(torch.load(OUT/'continued-full.pt',map_location='cpu',weights_only=False)['model']);planner=ResourceSequenceHead(mode).to('cuda:0');planner.load_state_dict(torch.load(OUT/('sequence-'+mode+'.pt'),map_location='cpu',weights_only=False)['model']);actors[mode]=ResourceSequenceActor(base.combat,planner);pools[mode]=stack.enter_context(ProcessRollouts(actors[mode],env,workers=6,packed_observations=True,max_batch=32,wait_seconds=.003))
  for action_mode in ('greedy','sampled'):
   jobs=[]
   for mode in actors:
    actors[mode].greedy=action_mode=='greedy'
    for row in teachers:
     c=row['case']
     for split in ('train','heldout'):
      for repeat in range(1 if action_mode=='greedy' else 4):
       rng=torch.Generator(device='cuda:0').manual_seed(c['th']*10000+100+repeat).get_state();f=pools[mode].submit(c['scenario'] if split=='train' else c['heldout_scenario'],c['profile'],c['plan'],version=0,layout_id=c['train_id'] if split=='train' else c['heldout_id'],label='sequence-control-evaluation',inference_rng_state=rng);jobs.append((mode,action_mode,c,split,repeat,f))
   for mode,action_mode,c,split,repeat,f in jobs:
    e,_=f.result();record=dict(model=mode,action_mode=action_mode,split=split,th=c['th'],repeat=repeat,**{k:e[k] for k in ('layout_id','stars','damage','remaining','score','rejected_commands')});results.append(record);(OUT/'sequence-evaluation.json').write_text(json.dumps(results,indent=2));print('eval',json.dumps(record),flush=True)
 summary=[]
 for mode in actors:
  for action_mode in ('greedy','sampled'):
   for split in ('train','heldout'):
    rr=[r for r in results if r['model']==mode and r['action_mode']==action_mode and r['split']==split];summary.append(dict(model=mode,action_mode=action_mode,split=split,cases=len(rr),stars=float(np.mean([r['stars'] for r in rr])),damage=float(np.mean([r['damage'] for r in rr])),three_star_rate=float(np.mean([r['stars']==3 for r in rr]))))
 (OUT/'sequence-summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)


def main():
 teachers=pickle.load((OUT/'teachers.pkl').open('rb'))
 (OUT/'sequence-protocol.json').write_text(json.dumps(dict(hypothesis='Resource/count substitution restored three original training maps using existing learned cells, whereas static-resource interaction and extra numeric state summaries did not help. Test coherent decision memory tied to initial formation and explicit previous action identity.',architecture='Same frozen shared spatial backbone and current-state combat GRU; same-size extra GRU128/controller in both arms, with residual resource/count/cell outputs. Control sees current combat state; treatment additionally sees initial fused formation/army context and previous actual selected resource/kind/count/cell.',training='Same four native three-star TRAIN traces; exact same head shapes, LR 1e-3, up to 1500 cached supervised passes; no validation trajectories or rewards used for fitting',visibility='Initial context and previous own action are player-observable; original masks and WAIT retained. No teacher sequence available at evaluation.',decision='Select on fresh native outcomes and heldout direction, not cached fitting loss. Small capability diagnosis before full-dataset PPO integration.',source='continued-full.pt'),indent=2))
 with ThreadPoolExecutor(max_workers=2) as executor:
  jobs=[executor.submit(fit,mode,device,teachers) for mode,device in [('dynamic-only','cuda:2'),('plan-context','cuda:3')]]
  for f in jobs:f.result()
 evaluate(teachers)
if __name__=='__main__':main()
