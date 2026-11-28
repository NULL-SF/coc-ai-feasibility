"""Targeted semantic-state readout versus the completed matched coverage control."""
import json,pickle,torch,numpy as np
from pathlib import Path
from contextlib import ExitStack
from training.spatial_models import SharedSpatialPolicy
from training.semantic_state import attach_semantic_backbone,FEATURE_NAMES
from training.recurrent_replay import recurrent_windows
from training.process_rollout import ProcessRollouts
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.probe_real_layout_learning import OUT

def main():
 torch.set_num_threads(1);torch.manual_seed(17);data=pickle.load((OUT/'aggregated-teachers.pkl').open('rb'));selected=pickle.load((OUT/'teachers.pkl').open('rb'));source=torch.load(OUT/'continued-full.pt',map_location='cpu',weights_only=False)
 model=SharedSpatialPolicy().to('cuda:3');model.load_state_dict(source['model'])
 with torch.no_grad():refs=[model.combat.distributions(r['steps'][0]['observation'])[0].logits for r in selected]
 attach_semantic_backbone(model)
 initial_error=0.
 with torch.no_grad():
  for r,ref in zip(selected,refs):
   actual=model.combat.distributions(r['steps'][0]['observation'])[0].logits
   initial_error=max(initial_error,float((actual-ref).abs().max()))
   torch.testing.assert_close(actual,ref,atol=1e-6,rtol=1e-6)
 for p in model.draft.parameters():p.requires_grad_(False)
 parameters=[p for p in model.parameters() if p.requires_grad];optimizer=torch.optim.Adam(parameters,lr=1e-4);trajectories=[(r['steps'],[0.]*len(r['steps']),[0.]*len(r['steps'])) for r in data];total=sum(len(t[0]) for t in trajectories);curve=[]
 (OUT/'semantic-protocol.json').write_text(json.dumps(dict(hypothesis='Unselected account options dominate inventory pooling, while dynamic inventory temporal variation is below one percent on recorded combat states. Explicit public dynamic-state readout may improve conditioning without increasing the spatial backbone.',source='continued-full.pt after 360 teacher passes',control='aggregated-success.pt / aggregation-protocol.json: same source, same 16 TRAIN success traces, same LR 1e-4, same fresh Adam and 60 full-batch passes',change='40 public semantic combat quantities through a 40->64->256 zero-start residual added to shared fused features; all original grid, entity and account inputs retained',features=FEATURE_NAMES,initial_resource_outputs_max_error=initial_error,initial_output_tolerance=1e-6,parameters=model.parameter_counts(),selection='Fresh native single-rollout outcomes versus matched aggregated-success control; diagnostic only, no automatic production promotion'),indent=2))
 for epoch in range(61):
  optimizer.zero_grad(set_to_none=True);losses=[]
  for window,lp,_,_ in recurrent_windows(model.combat,trajectories,window_size=8):
   if epoch<60:(-lp.sum()/total).backward()
   losses.extend((-lp).detach().cpu().tolist())
  if epoch%10==0:
   r=dict(epoch=epoch,nll=float(np.mean(losses)));curve.append(r);(OUT/'semantic-curve.json').write_text(json.dumps(curve,indent=2));print(json.dumps(r),flush=True)
  if epoch==60:break
  torch.nn.utils.clip_grad_norm_(parameters,1.);optimizer.step()
 torch.save(dict(model=model.cpu().state_dict(),variant='semantic-state',extra_passes=60),OUT/'semantic-state.pt')
 eval_model=attach_semantic_backbone(SharedSpatialPolicy()).to('cuda:0');eval_model.load_state_dict(torch.load(OUT/'semantic-state.pt',map_location='cpu',weights_only=False)['model']);rows=[]
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pool=stack.enter_context(ProcessRollouts(eval_model.combat,env,workers=8,packed_observations=True,max_batch=32,wait_seconds=.003));jobs=[]
  for record in selected:
   c=record['case']
   for split in ('train','heldout'):
    for repeat in range(4):
     rng=torch.Generator(device='cuda:0').manual_seed(c['th']*10000+100+repeat).get_state();f=pool.submit(c['scenario'] if split=='train' else c['heldout_scenario'],c['profile'],c['plan'],version=0,layout_id=c['train_id'] if split=='train' else c['heldout_id'],label='semantic-state-probe',inference_rng_state=rng);jobs.append((c,split,repeat,f))
  for c,split,repeat,f in jobs:
   e,_=f.result();r=dict(model='semantic-state',split=split,th=c['th'],repeat=repeat,**{k:e[k] for k in ('layout_id','stars','damage','remaining','score','rejected_commands')});rows.append(r);(OUT/'semantic-evaluation.json').write_text(json.dumps(rows,indent=2));print('eval',json.dumps(r),flush=True)
 summary=[]
 for split in ('train','heldout'):
  rr=[r for r in rows if r['split']==split];summary.append(dict(model='semantic-state',split=split,cases=len(rr),stars=float(np.mean([r['stars'] for r in rr])),damage=float(np.mean([r['damage'] for r in rr])),three_star_rate=float(np.mean([r['stars']==3 for r in rr]))))
 (OUT/'semantic-summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
