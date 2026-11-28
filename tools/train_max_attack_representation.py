"""Same-parameter representation-learning control, including army planning.

Compare adaptation of the existing fusion/memories with learning the entire
shared field encoder. Same native-verified TRAIN examples and spatial-reference
KL; assess fixed-army combat and complete own-draft attacks separately.
"""
import argparse,gzip,json,pickle,random,time,hashlib
from pathlib import Path
from contextlib import ExitStack
import torch
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import sample_plan
from training.observation_transport import entity_arrays
from training.representation_supervision import configure_learning,phase_backward
from training.layout_tasks import ATTACK_POLICY
from training.layout_exploration import evaluation_rank
from training.process_rollout import ProcessRollouts
from tools.probe_resource_sequence_learning import cache
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
ROOT=Path('runs/attack-model-research-20261119-max');CORPUS=ROOT/'corpus427';STUDY=ROOT/'representation-learning';SOURCE=Path('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt')
def save(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)
def load_teachers():
 with gzip.open(CORPUS/'draft-teachers.pkl.gz','rb') as f:drafts={r['case']['entry']['id']:r['draft_steps'] for r in pickle.load(f)}
 teachers=[];reference_index=0;positive={r['index'] for r in json.loads((CORPUS/'results.json').read_text()) if r['stars']==3}
 for path in sorted(CORPUS.glob('teacher-*.pkl.gz')):
  if int(path.name.split('.')[0].split('-')[-1]) not in positive:continue
  with gzip.open(path,'rb') as f:r=pickle.load(f)
  if r['episode']['stars']!=3:raise RuntimeError('Teacher outcome index mismatch')
  r['draft']=drafts[r['case']['entry']['id']]
  for step in r['steps']:step['reference_index']=reference_index;reference_index+=1
  teachers.append(r)
 return teachers

def prepare_reference(device):
 STUDY.mkdir(exist_ok=True);teachers=load_teachers();data=cache(teachers,device,source_path=SOURCE);torch.save(dict(layout_ids=[r['case']['entry']['id'] for r in teachers],cell_logits=data['base_cell'].cpu(),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest()),STUDY/'spatial-reference.pt');print('REFERENCE',len(teachers),data['base_cell'].shape,flush=True)

def pack_teachers(teachers):
 # Keep one numeric entity payload for each immutable draft prefix map.
 shared={}
 for r in teachers:
  for steps in (r['draft'],r['steps']):
   for step in steps:
    obs=step['observation']
    if 'entity_arrays' not in obs:
     key=id(obs['entities'])
     if key not in shared:shared[key]=entity_arrays(obs['entities'])
     obs['entity_arrays']=shared[key];del obs['entities']

class Evaluator:
 def __init__(self,model,workers):
  self.model=model;self.stack=ExitStack();svc=self.stack.enter_context(HostBionicService());env=self.stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True));self.pool=self.stack.enter_context(ProcessRollouts(model.combat,env,workers=workers,packed_observations=True,max_batch=32,wait_seconds=.003));self.cases=json.loads((ROOT/'full-validation-cases.json').read_text());self.fixed_rng=torch.load(ROOT/'validation-rng.pt',map_location='cpu',weights_only=False)
 def close(self):self.stack.close()
 def evaluate(self,mode):
  jobs=[];began=time.monotonic();model=self.model;model.eval();device=model.device
  for c in self.cases:
   if mode=='joint':
    seed=71000+c['index'];torch.manual_seed(seed);random.seed(seed);plan,_=sample_plan(model.draft,c['scenario'],c['profile']);rng=torch.cuda.get_rng_state(device)
   else:plan=c['plan'];rng=self.fixed_rng[c['index']]
   f=self.pool.submit(c['scenario'],c['profile'],plan,version=0,layout_id=c['layout_id'],label='representation-'+mode,inference_rng_state=rng);jobs.append((c,plan,f))
  rows=[]
  for c,plan,f in jobs:
   e,_=f.result();rows.append(dict(layout_id=c['layout_id'],th=c['th'],plan=plan,**{k:e[k] for k in ('stars','damage','remaining','score','decisions','rejected_commands')}))
  return dict(mode=mode,cases=len(rows),three_star_rate=sum(r['stars']==3 for r in rows)/len(rows),mean_stars=sum(r['stars'] for r in rows)/len(rows),mean_damage=sum(r['damage'] for r in rows)/len(rows),mean_score=sum(r['score'] for r in rows)/len(rows),wall_seconds=time.monotonic()-began,results=rows)

def train(args):
 out=args.output;out.mkdir(exist_ok=True)
 if (out/'latest.pt').exists() and not args.resume:raise RuntimeError('Existing experiment: use --resume or a new output directory')
 teachers=load_teachers();pack_teachers(teachers);ref=torch.load(STUDY/'spatial-reference.pt',map_location='cpu',weights_only=False);assert ref['layout_ids']==[r['case']['entry']['id'] for r in teachers];assert ref['source_sha256']==hashlib.sha256(SOURCE.read_bytes()).hexdigest();reference=ref['cell_logits'].to(args.device);torch.manual_seed(17);model=SharedSpatialPolicy().to(args.device);model.load_state_dict(torch.load(SOURCE,map_location='cpu',weights_only=False)['model']);configure_learning(model,args.mode);model.backbone.deduplicate_draft=True
 optimizer=torch.optim.Adam([dict(params=[p for p in model.backbone.parameters() if p.requires_grad],lr=1e-4/3),dict(params=[p for h in (model.draft,model.combat) for p in h.parameters() if p.requires_grad],lr=1e-4)]);parameters=[p for p in model.parameters() if p.requires_grad];protocol=dict(mode=args.mode,attack_policy=ATTACK_POLICY,teachers=len(teachers),parameters=model.parameter_counts(),trainable_parameters=sum(p.numel() for p in parameters),source=str(SOURCE),objective='Per-map and per-phase balanced resource/count likelihood on native winning TRAIN draft and combat trajectories; spatial KL to original policy, coefficient1. No arbitrary exact-coordinate cloning. Value and spatial readout weights frozen; fusion/memory or entire shared representation learns.',optimizer='Adam, backbone1e-4/3, phase heads1e-4, gradient clip1,16decision TBPTT',minibatch_episodes=args.batch,stopping=f'At least{args.minimum_epochs}teacher passes, then {args.patience}complete joint-validation evaluations without another three-star case; validation every{args.evaluate_every}passes. Native plateau, not a global-optimality claim.',evaluation='All97unique validation layouts; fixed original-source army and own freshly drafted army measured separately; original CPU simulation, max offense levels. Three-star-first checkpoint selection; no test data or production promotion.');save(out/'protocol.json',protocol);metrics=(out/'metrics.jsonl').open('a',buffering=1);history=[];initial_rows=[r for r in json.loads((ROOT/'max-architecture-results.json').read_text()) if r['variant']=='source-ppo'];initial_result=dict(three_star_rate=sum(r['stars']==3 for r in initial_rows)/len(initial_rows),mean_stars=sum(r['stars'] for r in initial_rows)/len(initial_rows),mean_damage=sum(r['damage'] for r in initial_rows)/len(initial_rows),results=initial_rows);best_rank=evaluation_rank(initial_result,'three_star_first');best_primary=initial_result['three_star_rate'];patience=0;start_epoch=0;began=time.monotonic();evaluator=None
 def checkpoint(name,epoch):
  path=out/name;tmp=path.with_suffix('.tmp');torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},epoch=epoch,mode=args.mode,optimizer=optimizer.state_dict(),best_rank=best_rank,best_primary=best_primary,patience=patience,attack_policy=ATTACK_POLICY,protocol=protocol,history=history,scope='Supervised representation-learning experiment; native evaluation required, not a production checkpoint'),tmp);tmp.replace(path)
 if args.resume:
  state=torch.load(out/'latest.pt',map_location='cpu',weights_only=False);assert state['mode']==args.mode and state['attack_policy']==ATTACK_POLICY;model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);start_epoch=state['epoch'];history=state['history'];best_rank=tuple(state['best_rank']);best_primary=state['best_primary'];patience=state['patience']
 else:checkpoint('initial.pt',0);checkpoint('best.pt',0)
 try:
  for epoch in range(start_epoch+1,args.maximum_epochs+1 if args.maximum_epochs else 1000000):
   model.train();order=list(range(len(teachers)));random.Random(17000+epoch).shuffle(order);statistics=torch.zeros(3,device=args.device);phase_cosines=[];batches=0;epoch_start=time.monotonic();save(out/'status.json',dict(state='training',epoch=epoch,teachers=len(teachers)))
   for first in range(0,len(order),args.batch):
    batch=[teachers[i] for i in order[first:first+args.batch]];optimizer.zero_grad(set_to_none=True);parts=phase_backward(model.draft,[r['draft'] for r in batch]);shared=[p for p in model.backbone.parameters() if p.requires_grad];draft_gradient=torch.cat([(p.grad.detach() if p.grad is not None else torch.zeros_like(p)).flatten() for p in shared]);parts+=phase_backward(model.combat,[r['steps'] for r in batch],reference);combined=torch.cat([(p.grad.detach() if p.grad is not None else torch.zeros_like(p)).flatten() for p in shared]);combat_gradient=combined-draft_gradient;phase_cosines.append((draft_gradient.dot(combat_gradient)/(draft_gradient.norm()*combat_gradient.norm()).clamp_min(1e-12)).detach());norm=torch.nn.utils.clip_grad_norm_(parameters,1.)
    if not torch.isfinite(norm):raise RuntimeError('Non-finite supervised representation gradient')
    optimizer.step();statistics+=parts;batches+=1
   averages=(statistics/batches).cpu().tolist();row=dict(event='train',epoch=epoch,resource_nll=averages[0],count_nll=averages[1],spatial_kl=averages[2],backbone_phase_gradient_cosine=float(torch.stack(phase_cosines).mean()),gradient_norm=float(norm),seconds=time.monotonic()-epoch_start,total_seconds=time.monotonic()-began);metrics.write(json.dumps(row)+'\n');metrics.flush();print(json.dumps(row),flush=True);checkpoint('latest.pt',epoch)
   if epoch%args.evaluate_every:continue
   if evaluator is None:evaluator=Evaluator(model,args.workers)
   save(out/'status.json',dict(state='evaluating-fixed-and-joint',epoch=epoch));fixed=evaluator.evaluate('fixed-army');joint=evaluator.evaluate('joint');save(out/f'validation-{epoch:04d}.json',dict(epoch=epoch,fixed_army=fixed,joint=joint));summary=dict(event='validation',epoch=epoch,fixed_army={k:v for k,v in fixed.items() if k!='results'},joint={k:v for k,v in joint.items() if k!='results'});history.append(summary);metrics.write(json.dumps(summary)+'\n');metrics.flush();save(out/'history.json',history);print(json.dumps(summary),flush=True);rank=evaluation_rank(joint,'three_star_first')
   if best_rank is None or rank>best_rank:best_rank=rank;checkpoint('best.pt',epoch)
   if joint['three_star_rate']>best_primary+1e-8:best_primary=joint['three_star_rate'];patience=0
   else:patience+=1
   checkpoint('latest.pt',epoch);save(out/'status.json',dict(state='training',epoch=epoch,best_three_star_rate=best_primary,patience=patience,minimum_epochs=args.minimum_epochs))
   if epoch>=args.minimum_epochs and patience>=args.patience:
    result=dict(state='native-validation-plateau',epoch=epoch,best_three_star_rate=best_primary,best_rank=best_rank,history=history,wall_seconds=time.monotonic()-began);save(out/'summary.json',result);save(out/'status.json',result);break
  else:save(out/'status.json',dict(state='screening-budget',epoch=epoch,convergence_claim=False))
 except BaseException as error:
  import traceback
  save(out/'failure.json',dict(error=str(error),traceback=traceback.format_exc()));save(out/'status.json',dict(state='failed',error=str(error)));raise
 finally:
  metrics.close()
  if evaluator is not None:evaluator.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare-reference',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--mode',choices=['fusion-memory','full-backbone']);p.add_argument('--output',type=Path);p.add_argument('--device',default='cuda:0');p.add_argument('--batch',type=int,default=16);p.add_argument('--minimum-epochs',type=int,default=80);p.add_argument('--evaluate-every',type=int,default=10);p.add_argument('--patience',type=int,default=5);p.add_argument('--maximum-epochs',type=int,default=0);p.add_argument('--workers',type=int,default=6);a=p.parse_args();torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
 if a.prepare_reference:prepare_reference(a.device)
 else:
  if not a.mode or not a.output:p.error('--mode and --output are required for learning')
  train(a)
if __name__=='__main__':main()
