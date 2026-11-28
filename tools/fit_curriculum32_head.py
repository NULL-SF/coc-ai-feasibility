"""Scale the matched existing-head capacity test to native curriculum evidence.

Keep the original shared architecture. Fit only readout parameters on verified
TRAIN successes, then evaluate all 32 curriculum maps and every unique original
validation map. Fixed-army evaluation isolates combat learning from drafting.
"""
import gzip,json,pickle,time,math,random
from pathlib import Path
from contextlib import ExitStack
import torch,numpy as np
from torch.nn import functional as F
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from training.spatial_draft import sample_plan
from training.process_rollout import ProcessRollouts
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.probe_resource_sequence_learning import cache
from tools.probe_existing_head_fit import Decoder,Actor
ROOT=Path('runs/strategy-diagnosis-20261119');OUT=ROOT/'curriculum32';SOURCE=ROOT/'real-layout-fit/existing-head-fit.pt'

def write(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)

def main():
 torch.set_num_threads(1);assets=[]
 for path in sorted(OUT.glob('teacher-*.pkl.gz')):
  with gzip.open(path,'rb') as f:assets.append(pickle.load(f))
 if len(assets)!=32:raise RuntimeError('Run the 32-map native coverage audit first')
 teachers=[r for r in assets if r['episode']['stars']==3];catalog=json.loads(Path('runs/layout-exploration-20261116/catalog.json').read_text())
 write(OUT/'headfit-protocol.json',dict(hypothesis='The original architecture learned four reachable native maps under successful-trajectory readout fitting. Test whether this capacity and closed-loop execution scale to more geometry before adding parameters.',source=str(SOURCE),teachers=len(teachers),all_curriculum_maps=len(assets),parameters='Same original shared policy; frozen spatial encoder, phase GRUs and candidate encoders; only existing combat resource/count/cell readouts optimized',fit='Native three-star TRAIN traces only; all failed/non-three-star maps retained in coverage and evaluation. Per-map balanced action likelihood, Adam 1e-3, up to 2000 cached passes',evaluation='Greedy and sampled combat on all 32 curriculum maps; sampled combat on all 97 unique validation maps. Validation armies generated once by the existing D32 drafting policy at the original per-case account seeds; this isolates combat, not end-to-end army-plan learning.',decision='Read resource/count/cell fitting errors together with native closed-loop outcomes. Add a targeted decoder only if its corresponding failure is supported. No automatic production checkpoint promotion.'))
 write(OUT/'headfit-progress.json',dict(state='encoding-native-teacher-states',positive_maps=len(teachers),all_maps=32))
 data=cache(teachers,'cuda:2',source_path=SOURCE);source=torch.load(SOURCE,map_location='cpu',weights_only=False);model=SharedSpatialPolicy().to('cuda:2');model.load_state_dict(source['model']);decoder=Decoder(model.combat).to('cuda:2');optimizer=torch.optim.Adam(decoder.parameters(),lr=1e-3);lengths=torch.tensor([len(r['steps']) for r in teachers],device='cuda:2');weights=1/(len(teachers)*lengths[data['owners']]);curve=[];began=time.monotonic()
 for epoch in range(2001):
  r,c,xy=decoder(data);rl=F.cross_entropy(r,data['resource'],reduction='none');cl=F.cross_entropy(c,data['count'],reduction='none');xl=F.cross_entropy(xy,data['cell'],reduction='none')*data['spatial'];loss=((rl+cl+xl)*weights).sum()
  if epoch%50==0:
   metrics=dict(epoch=epoch,nll=float(loss.detach()),resource_nll=float((rl*weights).sum().detach()),count_nll=float((cl*weights).sum().detach()),cell_nll=float((xl*weights).sum().detach()),resource_accuracy=float((r.argmax(1)==data['resource']).float().mean()),count_accuracy=float((c.argmax(1)==data['count']).float().mean()),seconds=time.monotonic()-began);curve.append(metrics);write(OUT/'headfit-curve.json',curve);write(OUT/'headfit-progress.json',dict(state='fitting',positive_maps=len(teachers),all_maps=32,**metrics));print('fit',json.dumps(metrics),flush=True)
  if epoch==2000 or (epoch>=500 and float(loss.detach())<.05):break
  optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(decoder.parameters(),1.);optimizer.step()
 for name in ('resource_head','count_head','cell_query','cell_bias'):getattr(model.combat,name).load_state_dict(getattr(decoder,name).state_dict())
 checkpoint=OUT/'existing-head-student.pt';torch.save(dict(model=model.cpu().state_dict(),architecture='original-shared-spatial-gru',teacher_maps=len(teachers),epochs=epoch,scope='Combat capacity prototype; fixed-army evaluation, not promoted end-to-end policy'),checkpoint);del data,decoder;torch.cuda.empty_cache()
 # Build original-protocol validation armies once, before actor requests start.
 baseline=SharedSpatialPolicy().to('cuda:0');baseline.load_state_dict(torch.load('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt',map_location='cpu',weights_only=False)['model']);planned=[];validation=[item for item in catalog['eligible'] if item['split']=='validation'];assert len(validation)==97 and len({i['entry']['id'] for i in validation})==97
 for i,item in enumerate(validation):
  seed=71000+i;torch.manual_seed(seed);random.seed(seed);scenario,profile=task_from_record(item,seed);plan,_=sample_plan(baseline.draft,scenario,profile);planned.append(dict(index=i,item=item,scenario=scenario,profile=profile,plan=plan,rng=torch.cuda.get_rng_state('cuda:0')))
 del baseline;torch.cuda.empty_cache();student=SharedSpatialPolicy().to('cuda:2');student.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model']);actor=Actor(student.combat);rows=[]
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pool=stack.enter_context(ProcessRollouts(actor,env,workers=10,packed_observations=True,max_batch=32,wait_seconds=.003))
  for mode in ('greedy','sampled'):
   actor.greedy=mode=='greedy';jobs=[]
   for record in assets:
    case=record['case'];rng=torch.Generator(device='cuda:2').manual_seed(570000+case['index']).get_state();f=pool.submit(case['scenario'],case['profile'],record['episode']['plan'],version=0,layout_id=case['entry']['id'],label='curriculum32-capacity',inference_rng_state=rng);jobs.append((case,record['episode']['stars'],f))
   for case,teacher_stars,f in jobs:
    try:
     e,_=f.result();row=dict(split='curriculum32',mode=mode,index=case['index'],layout_id=case['entry']['id'],th=case['profile']['townhall_level'],teacher_stars=teacher_stars,**{k:e[k] for k in ('stars','damage','remaining','score','rejected_commands')},completed=True)
    except Exception as error:row=dict(split='curriculum32',mode=mode,index=case['index'],layout_id=case['entry']['id'],th=case['profile']['townhall_level'],teacher_stars=teacher_stars,completed=False,error=str(error))
    rows.append(row);write(OUT/'headfit-evaluation.json',rows);write(OUT/'headfit-progress.json',dict(state='evaluating-curriculum',mode=mode,completed=len(rows),expected_curriculum_battles=64));print('eval',json.dumps(row),flush=True)
  actor.greedy=False;jobs=[]
  for case in planned:
   f=pool.submit(case['scenario'],case['profile'],case['plan'],version=0,layout_id=case['item']['entry']['id'],label='curriculum32-full-validation',inference_rng_state=case['rng']);jobs.append((case,f))
  for case,f in jobs:
   try:
    e,_=f.result();row=dict(split='validation',mode='sampled',index=case['index'],layout_id=case['item']['entry']['id'],th=case['profile']['townhall_level'],**{k:e[k] for k in ('stars','damage','remaining','score','rejected_commands')},completed=True)
   except Exception as error:row=dict(split='validation',mode='sampled',index=case['index'],layout_id=case['item']['entry']['id'],th=case['profile']['townhall_level'],completed=False,error=str(error))
   rows.append(row);write(OUT/'headfit-evaluation.json',rows);write(OUT/'headfit-progress.json',dict(state='evaluating-unique-full-validation',completed=sum(r['split']=='validation' for r in rows),total=97));print('val',json.dumps(row),flush=True)
 summary=[]
 for split,mode in [('curriculum32','greedy'),('curriculum32','sampled'),('validation','sampled')]:
  rr=[r for r in rows if r['split']==split and r['mode']==mode];completed=[r for r in rr if r['completed']];known=[r for r in rr if r.get('teacher_stars')==3]
  summary.append(dict(split=split,mode=mode,cases=len(rr),failed=len(rr)-len(completed),mean_stars_completed=float(np.mean([r['stars'] for r in completed])) if completed else None,mean_damage_completed=float(np.mean([r['damage'] for r in completed])) if completed else None,three_star_rate=sum(r.get('stars')==3 and r['completed'] for r in rr)/len(rr),known_reachable_three_star_rate=sum(r.get('stars')==3 and r['completed'] for r in known)/len(known) if known else None))
 result=dict(state='capacity_audit_complete',architecture='original-shared-spatial-gru',fit=curve[-1],teacher_maps=len(teachers),results=summary,baseline_reference='runs/layout-exploration-20261116/reward-D-20261119/latest-full-validation.json (original same-army-generation validation protocol)',decision='Inspect fitting components and native execution separately before selecting a decoder change; prototype remains unpublished. Fixed-army combat validation does not establish end-to-end drafting performance.')
 write(OUT/'headfit-summary.json',result);write(OUT/'headfit-progress.json',result);print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
