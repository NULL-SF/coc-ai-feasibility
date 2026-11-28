"""Test recoverable combat information in the original PPO encoder at max levels.

Start from the original PPO checkpoint, not the four-map adapted backbone. Only
existing combat readouts learn; original draft and shared encoder stay intact.
"""
import gzip,json,pickle,time,math
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import as_completed
import torch
from torch.nn import functional as F
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from tools.probe_resource_sequence_learning import cache
from tools.probe_existing_head_fit import Decoder,Actor
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
from training.layout_tasks import ATTACK_POLICY
ROOT=Path('runs/attack-model-research-20261119-max');SOURCE=Path('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt')
def save(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)
def main():
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;records=[]
 for path in sorted((ROOT/'teachers32').glob('teacher-*.pkl.gz')):
  with gzip.open(path,'rb') as f:records.append(pickle.load(f))
 assert len(records)==32;teachers=[r for r in records if r['episode']['stars']==3];save(ROOT/'max-readout-protocol.json',dict(hypothesis='Earlier broader head fitting started from a four-map-adapted encoder. Test original PPO representations directly with fresh max-level successful TRAIN states before attributing failure to model size.',source=str(SOURCE),attack_policy=ATTACK_POLICY,teachers=len(teachers),fit='Original architecture, no added parameters. Frozen original spatial encoder, phase GRUs and candidate encoders. Per-map-balanced action likelihood on native winning TRAIN programs, Adam1e-3, 3000 cached passes.',evaluation='All32 TRAIN curriculum maps greedy, then full97 unique validation sampled using fixed max-level armies and RNG from the new original-PPO baseline. Original draft and encoder remain identical to PPO source.',interpretation='Frozen-head fitting only tests recoverability from this representation; inability to fit is not proof that the full network lacks capacity. Native success and heldout generalization must be checked separately.'))
 save(ROOT/'max-readout-progress.json',dict(state='encoding-teachers',teacher_maps=len(teachers)));data=cache(teachers,'cuda:3',source_path=SOURCE);model=SharedSpatialPolicy().to('cuda:3');model.load_state_dict(torch.load(SOURCE,map_location='cpu',weights_only=False)['model']);decoder=Decoder(model.combat).to('cuda:3');optimizer=torch.optim.Adam(decoder.parameters(),lr=1e-3);lengths=torch.tensor([len(r['steps']) for r in teachers],device='cuda:3');weights=1/(len(teachers)*lengths[data['owners']]);curve=[];began=time.monotonic()
 for epoch in range(3001):
  r,c,xy=decoder(data);rl=F.cross_entropy(r,data['resource'],reduction='none');cl=F.cross_entropy(c,data['count'],reduction='none');xl=F.cross_entropy(xy,data['cell'],reduction='none')*data['spatial'];loss=((rl+cl+xl)*weights).sum()
  if epoch%100==0:
   row=dict(epoch=epoch,nll=float(loss.detach()),resource_nll=float((rl*weights).sum().detach()),count_nll=float((cl*weights).sum().detach()),cell_nll=float((xl*weights).sum().detach()),resource_accuracy=float((r.argmax(1)==data['resource']).float().mean()),count_accuracy=float((c.argmax(1)==data['count']).float().mean()),seconds=time.monotonic()-began);curve.append(row);save(ROOT/'max-readout-curve.json',curve);save(ROOT/'max-readout-progress.json',dict(state='fitting',**row));print('fit',json.dumps(row),flush=True)
  if epoch==3000:break
  optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(decoder.parameters(),1.);optimizer.step()
 for name in ('resource_head','count_head','cell_query','cell_bias'):getattr(model.combat,name).load_state_dict(getattr(decoder,name).state_dict())
 torch.save(dict(model=model.cpu().state_dict(),attack_policy=ATTACK_POLICY,source=str(SOURCE),fit_scope='Max-level original readout capability probe, no production promotion'),ROOT/'max-readout-fit.pt');del decoder,data;torch.cuda.empty_cache();student=SharedSpatialPolicy().to('cuda:3');student.load_state_dict(torch.load(ROOT/'max-readout-fit.pt',map_location='cpu',weights_only=False)['model']);actor=Actor(student.combat);rows=[];validation=json.loads((ROOT/'full-validation-cases.json').read_text());validation_rng=torch.load(ROOT/'validation-rng.pt',map_location='cpu',weights_only=False)
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pool=stack.enter_context(ProcessRollouts(actor,env,workers=10,packed_observations=True,max_batch=32,wait_seconds=.003))
  for split in ('train','validation'):
   actor.greedy=split=='train';pending={}
   for record in records if split=='train' else validation:
    if split=='train':
     c=record['case'];scenario,profile,plan=c['scenario'],c['profile'],record['episode']['plan'];ident=c['entry']['id'];th=profile['townhall_level'];meta=dict(teacher_stars=record['episode']['stars'])
    else:scenario,profile,plan=record['scenario'],record['profile'],record['plan'];ident=record['layout_id'];th=record['th'];meta={}
    # Regenerate the baseline's post-draft private RNG from a saved CPU tensor.
    if split=='validation':rng=validation_rng[record['index']]
    else:rng=torch.Generator(device='cuda:3').manual_seed(570000+c['index']).get_state()
    f=pool.submit(scenario,profile,plan,version=0,layout_id=ident,label='max-original-readout',inference_rng_state=rng);pending[f]=(ident,th,meta)
   for f in as_completed(pending):
    ident,th,meta=pending[f];e,_=f.result();row=dict(split=split,layout_id=ident,th=th,**meta,**{k:e[k] for k in ('stars','damage','decisions','rejected_commands')});rows.append(row);save(ROOT/'max-readout-results.json',rows);save(ROOT/'max-readout-progress.json',dict(state='evaluating-'+split,completed=len(rows),total=129));print('eval',json.dumps(row),flush=True)
 summary=[]
 for split in ('train','validation'):
  rr=[r for r in rows if r['split']==split];known=[r for r in rr if r.get('teacher_stars')==3];summary.append(dict(split=split,cases=len(rr),mean_stars=sum(r['stars'] for r in rr)/len(rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr),known_reachable_three_star_rate=sum(r['stars']==3 for r in known)/len(known) if known else None))
 result=dict(state='complete',fit=curve[-1],results=summary);save(ROOT/'max-readout-summary.json',result);save(ROOT/'max-readout-progress.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
