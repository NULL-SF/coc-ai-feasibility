"""Nested, matched controls chosen after the 45% ->85% resource-oracle result.

No spatial decoder or simulation changes. Compare the existing resource/count
heads, equal-size extra feedforward capacity, initial/previous-action context,
and additional recurrent decision memory. TRAIN labels only; full97 validation.
"""
import json,gzip,pickle,time,math,copy,argparse
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor,as_completed
import torch
from torch.nn import functional as F
from training.resource_controller_probe import MatchedResourceController
from training.resource_sequence import ResourceSequenceActor
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from tools.probe_resource_sequence_learning import cache
from tools.probe_existing_head_fit import Decoder,Actor
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
ROOT=Path('runs/attack-model-research-20261119-max');OUT=ROOT/'resource-controllers';SOURCE=Path('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt');ARMS=[('existing','cuda:0'),('ff-dynamic','cuda:2'),('ff-context','cuda:3'),('gru-context','cuda:4')]
def save(path,value):
 t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(value,ensure_ascii=False,indent=2));t.replace(path)
def fit(variant,device,controller,teachers,shared_data):
 data={key:value.to(device) for key,value in shared_data.items()};source=torch.load(SOURCE,map_location='cpu',weights_only=False)
 if variant=='existing':
  base=SharedSpatialPolicy().to(device);base.load_state_dict(source['model']);controller=Decoder(base.combat)
  for name in ('cell_query','cell_bias'):getattr(controller,name).requires_grad_(False)
 controller=controller.to(device);optimizer=torch.optim.Adam([p for p in controller.parameters() if p.requires_grad],lr=1e-3);lengths=torch.tensor([len(r['steps']) for r in teachers],device=device);weights=1/(len(teachers)*lengths[data['owners']]);h=data['dynamic'][data['owners'],data['times']];n,rmax,_=data['encoded'].shape;joint=torch.cat((h[:,None,:].expand(-1,rmax,-1),data['encoded']),-1);idx=torch.arange(n,device=device);selected=data['encoded'][idx,data['resource']];curve=[];began=time.monotonic()
 for epoch in range(3001):
  if variant=='existing':
   r=controller.resource_head(joint).squeeze(-1).masked_fill(~data['resource_mask'],-1e9);c=controller.count_head(joint[idx,data['resource']]).masked_fill(~data['count_mask'],-1e9)
  else:
   states,_=controller.memory(controller.inputs(data['dynamic'],data['initial'],data['previous']));z=states[data['owners'],data['times']];r=(data['base_resource']+(data['encoded']*controller.resource_query(z)[:,None,:]).sum(-1)/math.sqrt(128)).masked_fill(~data['resource_mask'],-1e9);c=(data['base_count']+controller.count_delta(torch.cat((z,selected),-1))).masked_fill(~data['count_mask'],-1e9)
  rl=F.cross_entropy(r,data['resource'],reduction='none');cl=F.cross_entropy(c,data['count'],reduction='none');loss=((rl+cl)*weights).sum()
  if epoch%100==0:
   row=dict(epoch=epoch,nll=float(loss.detach()),resource_nll=float((rl*weights).sum().detach()),count_nll=float((cl*weights).sum().detach()),resource_accuracy=float((r.argmax(1)==data['resource']).float().mean()),count_accuracy=float((c.argmax(1)==data['count']).float().mean()),seconds=time.monotonic()-began);curve.append(row);save(OUT/(variant+'-curve.json'),curve);print(variant,json.dumps(row),flush=True)
  if epoch==3000:break
  optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([p for p in controller.parameters() if p.requires_grad],1.);optimizer.step()
 if variant=='existing':
  for name in ('resource_head','count_head'):getattr(base.combat,name).load_state_dict(getattr(controller,name).state_dict())
  state=dict(model=base.cpu().state_dict(),variant=variant)
 else:state=dict(controller=controller.cpu().state_dict(),variant=variant)
 state.update(source=str(SOURCE),teacher_maps=len(teachers),scope='Experimental max-offense resource/count learning only; spatial weights frozen and original; no promotion');torch.save(state,OUT/(variant+'.pt'));save(OUT/(variant+'-fit.json'),dict(variant=variant,fit=curve[-1],trainable_parameters=sum(p.numel() for p in controller.parameters() if p.requires_grad)))

def main():
 global OUT
 parser=argparse.ArgumentParser();parser.add_argument('--teacher-dir',type=Path,default=ROOT/'teachers32');parser.add_argument('--output',type=Path,default=OUT);parser.add_argument('--train-eval-maps',type=int,default=0);args=parser.parse_args();OUT=args.output
 OUT.mkdir(exist_ok=True);torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;teachers=[]
 for path in sorted(args.teacher_dir.glob('teacher-*.pkl.gz')):
  with gzip.open(path,'rb') as f:r=pickle.load(f)
  if r['episode']['stars']==3:teachers.append(r)
 evaluation_teachers=list(teachers)
 if args.train_eval_maps and len(teachers)>args.train_eval_maps:
  groups={th:[r for r in teachers if r['case']['profile']['townhall_level']==th] for th in sorted({r['case']['profile']['townhall_level'] for r in teachers})};evaluation_teachers=[];offset=0
  while len(evaluation_teachers)<args.train_eval_maps:
   for th,records in groups.items():
    if offset<len(records):evaluation_teachers.append(records[offset])
    if len(evaluation_teachers)==args.train_eval_maps:break
   offset+=1
 modules={}
 # Construct initialized experimental modules before asynchronous frozen encoding;
 # no shared-thread RNG initialization can change a compared arm.
 for variant,_ in ARMS:
  if variant=='existing':modules[variant]=None;continue
  torch.manual_seed(17);modules[variant]=MatchedResourceController(variant)
 save(OUT/'protocol.json',dict(reason='Full max-level TRAIN program resource/count substitutions improved native three-star from9/20 to17/20 while using the original learned cells. Test resource decision representation, not a generic whole-network sweep.',source=str(SOURCE),teacher_maps=len(teachers),teacher_dir=str(args.teacher_dir),training_evaluation_maps=len(evaluation_teachers),arms={'existing':'Original resource/count heads; no added parameters','ff-dynamic':'Extra current-state feedforward capacity; initial context and action token zeroed','ff-context':'Exactly same feedforward parameter shapes, also initial formation/army fused context and own previous chosen action token','gru-context':'Same context, added128decision GRU; active parameter count differs from feedforward by<0.2%'},controls=f'Original shared encoder, combat GRU, draft, candidate encoders and spatial logits frozen. Same{len(teachers)} native max-level TRAIN successful programs, per-map-balanced resource/count loss only, Adam1e-3,3000passes. No cell loss or trained cell adapter. Same full97 validation armies/RNG and same{len(evaluation_teachers)} TRAIN armies.',evaluation=f'Greedy and sampled{len(evaluation_teachers)}-map TRAIN combat, sampled full97 unique validation; each is one native rollout. No reference actions at inference. Full-sequence training uses teacher previous actions; autonomous evaluation uses only its actual own actions.',decision='Existing head matches larger adapters: prioritize data/optimization. FF-dynamic wins: extra decision capacity matters. FF-context beats dynamic: initial/previous-action context is useful. GRU-context beats matching FF: extra sequential memory is useful. Adopt only if native outcomes support it; modest direction can advance to the next stage. No production checkpoint is auto-promoted.',active_adapter_parameters={k:m.trainable_parameters() for k,m in modules.items() if m is not None}))
 save(OUT/'progress.json',dict(state='encoding-shared-teachers',arms=[a for a,d in ARMS],teacher_maps=len(teachers)))
 shared_data=cache(teachers,'cuda:0',source_path=SOURCE)
 # All four controls use exactly the same frozen features. Spatial logits/maps
 # are unused in resource-only fitting; retain the previous real action token.
 for key in ('maps','base_cell','cell_mask','cell','spatial'):shared_data.pop(key)
 torch.cuda.empty_cache()
 save(OUT/'progress.json',dict(state='fitting',arms=[a for a,d in ARMS],teacher_maps=len(teachers)))
 with ThreadPoolExecutor(max_workers=4) as executor:
  futures=[executor.submit(fit,variant,device,modules[variant],teachers,shared_data) for variant,device in ARMS]
  for f in as_completed(futures):f.result()
 del modules,shared_data;torch.cuda.empty_cache();results=[];validation=json.loads((ROOT/'full-validation-cases.json').read_text());rng_states=torch.load(ROOT/'validation-rng.pt',map_location='cpu',weights_only=False)
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pools={};actors={};models=[]
  for variant,device in ARMS:
   base=SharedSpatialPolicy().to(device);state=torch.load(OUT/(variant+'.pt'),map_location='cpu',weights_only=False);base.load_state_dict(state['model'] if variant=='existing' else torch.load(SOURCE,map_location='cpu',weights_only=False)['model']);base.eval();models.append(base)
   if variant=='existing':actor=Actor(base.combat)
   else:
    planner=MatchedResourceController(variant).to(device);planner.load_state_dict(state['controller']);planner.eval();actor=ResourceSequenceActor(base.combat,planner)
   actors[variant]=actor;pools[variant]=stack.enter_context(ProcessRollouts(actor,env,workers=4,packed_observations=True,max_batch=32,wait_seconds=.003))
  for split,mode in [('train','greedy'),('train','sampled'),('validation','sampled')]:
   pending={}
   for variant,device in ARMS:
    actors[variant].greedy=mode=='greedy'
    for record in evaluation_teachers if split=='train' else validation:
     if split=='train':
      c=record['case'];s,p,plan=c['scenario'],c['profile'],record['episode']['plan'];ident=c['entry']['id'];th=p['townhall_level'];rng=torch.Generator(device=device).manual_seed(570000+c['index']).get_state()
     else:s,p,plan=record['scenario'],record['profile'],record['plan'];ident=record['layout_id'];th=record['th'];rng=rng_states[record['index']]
     f=pools[variant].submit(s,p,plan,version=0,layout_id=ident,label='matched-resource-controller',inference_rng_state=rng);pending[f]=(variant,ident,th)
   for f in as_completed(pending):
    variant,ident,th=pending[f];e,_=f.result();row=dict(variant=variant,split=split,mode=mode,layout_id=ident,th=th,**{k:e[k] for k in ('stars','damage','decisions','rejected_commands')});results.append(row);save(OUT/'results.json',results);save(OUT/'progress.json',dict(state='evaluating',split=split,mode=mode,completed=len(results),total=len(ARMS)*(2*len(evaluation_teachers)+len(validation))));print('eval',json.dumps(row),flush=True)
 summary=[]
 for variant,_ in ARMS:
  for split,mode in [('train','greedy'),('train','sampled'),('validation','sampled')]:
   rr=[r for r in results if r['variant']==variant and r['split']==split and r['mode']==mode];summary.append(dict(variant=variant,split=split,mode=mode,cases=len(rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr),mean_stars=sum(r['stars'] for r in rr)/len(rr),mean_damage=sum(r['damage'] for r in rr)/len(rr)))
 result=dict(state='complete',results=summary,source_ppo_validation_reference=42/97,scope='Frozen shared original backbone and spatial decoder, no teacher actions at inference; only experimental combat resource/count controller differs.');save(OUT/'summary.json',result);save(OUT/'progress.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
