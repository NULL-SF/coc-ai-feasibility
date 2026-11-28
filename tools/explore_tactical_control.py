"""Fixed-army tactical understanding: TRAIN reference search, imitation, native evaluation."""
import argparse,copy,json,math,random,time,os
from pathlib import Path
from collections import Counter
from concurrent.futures import as_completed
import numpy as np
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.diagnose_strategy_stages import ControlActor
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from training.process_rollout import ProcessRollouts
from training.attack_imitation import imitation_windows
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
OUT=ROOT/os.environ.get('TACTICAL_OUT','tactical-control-study')
CORPUS=ROOT/'tactical-control-study/corpus'
FIT_BALANCE=os.environ.get('TACTICAL_BALANCE','kind')
WAIT_GATE=os.environ.get('TACTICAL_WAIT_GATE','0')=='1'
TACTICAL_CONTEXT=os.environ.get('TACTICAL_CONTEXT','0')=='1'
TACTICAL_CATEGORIES=os.environ.get('TACTICAL_CATEGORIES','0')=='1'
SOURCE=ROOT/'th11-complete-multi-wait/best.pt'

def save(path,data):
 p=path.with_suffix('.tmp');p.write_text(json.dumps(data,indent=2,ensure_ascii=False));p.replace(path)
def rank(e):return e['stars'],e['damage'],e['remaining'] if e['stars']==3 else 0

class RotatedTemplate:
 def __init__(self,model,k):self.device=model.device;self.base=ControlActor(model,'template');self.k=k
 def act_batch(self,observations,hiddens=None,**kw):
  transformed=[]
  extent=observations[0]['grid'].shape[-1] if 'grid' in observations[0] else observations[0]['resources'][0]['position_mask'].shape[-1]
  for o in observations:
   rows=[]
   for e in o['entities']:
    x,y=e['position']
    for _ in range(self.k):x,y=y,extent-x
    rows.append(dict(e,position=[x,y]))
   resources=[dict(r,position_mask=np.rot90(r['position_mask'],self.k)) if r['spatial'] else r for r in o['resources']]
   transformed.append(dict(o,entities=rows,resources=resources))
  result=self.base.act_batch(transformed,hiddens,**kw);outputs=[]
  for action,lp,value,h in result:
   if 'cell' in action:
    x,y=action['cell']%extent,action['cell']//extent
    for _ in range(self.k):x,y=extent-1-y,x
    action=dict(action,cell=y*extent+x)
   outputs.append((action,lp,value,h))
  return outputs

class EvaluationActor:
 def __init__(self,model,greedy):self.model=model;self.device=model.device;self.greedy=greedy
 def act_batch(self,*args,**kw):kw['greedy']=self.greedy;return self.model.act_batch(*args,**kw)

def load_model(device,state=None):
 state=state or torch.load(SOURCE,map_location='cpu',weights_only=False)
 model=SharedSpatialPolicy(recurrent=True,wait_gate=WAIT_GATE,tactical_context=TACTICAL_CONTEXT,tactical_categories=TACTICAL_CATEGORIES).to(device);result=model.load_state_dict(state['model'],strict=not (WAIT_GATE or TACTICAL_CONTEXT))
 if WAIT_GATE or TACTICAL_CONTEXT:assert not result.unexpected_keys and all(k.startswith(('combat.wait_gate.','combat.tactical_head.')) for k in result.missing_keys)
 return model,state

def collect():
 OUT.mkdir(exist_ok=False);(OUT/'corpus').mkdir();model,state=load_model('cuda:0');fixed=state['config']['fixed_attack'];records=[r for r in json.loads((ROOT/'th11-complete-catalog.json').read_text())['eligible'] if r['split']=='train'];rows=[];best={};started=time.monotonic()
 save(OUT/'protocol.json',dict(scope='All35TRAIN layouts only for reference selection and fitting; original fixed complete army and original CPU physics. Four rotated public-state entry controls. Held-out8validation used only for autonomous evaluation;7test untouched. Reference action probabilities are not PPO behavior probabilities.',source=str(SOURCE),source_version=state['version'],reference_rotations=[0,1,2,3],planned_fit_epochs=[4,12,24],wait_balance='Each action-kind has equal total imitation weight; native repeated WAIT states remain in ordered GRU replay.'))
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env:
  for k in range(4):
   with ProcessRollouts(RotatedTemplate(model.combat,k),env,workers=24,max_batch=32,wait_seconds=.003,packed_observations=False,packed_trajectories=True) as pool:
    jobs={}
    for i,item in enumerate(records):
     s,_=task_from_record(item,710000+i);s['policy_wait_ticks']=state['config']['wait_ticks'];jobs[pool.submit(s,fixed['profile'],fixed['plan'],version=state['version'],layout_id=item['entry']['id'],label='train-tactical-reference')]=(i,item)
    for f in as_completed(jobs):
     i,item=jobs[f];e,steps=f.result();assert not e['rejected_commands'];row=dict(index=i,layout_id=item['entry']['id'],rotation=k,**{key:e[key] for key in ['stars','damage','score','remaining','decisions','timings']});rows.append(row)
     if i not in best or rank(e)>rank(best[i]):
      best[i]=row;torch.save(dict(layout_id=item['entry']['id'],rotation=k,split='train',steps=steps,episode=e),OUT/'corpus'/f'case-{i:03d}.pt')
     save(OUT/'progress.json',dict(state='collecting-references',completed=len(rows),total=140,elapsed=time.monotonic()-started));save(OUT/'reference-results.json',rows)
   print('reference_rotation',k,'complete',flush=True)
 report=dict(state='complete',cases=35,reference_battles=len(rows),selected_three_star=sum(r['stars']==3 for r in best.values()),selected_mean_damage=np.mean([r['damage'] for r in best.values()]).item(),west_three_star=sum(r['stars']==3 for r in rows if r['rotation']==0),selected=list(best.values()),elapsed_seconds=time.monotonic()-started)
 save(OUT/'reference-summary.json',report);print(json.dumps(report),flush=True)

def statistics(parts):
 n=sum(len(p['kinds']) for p in parts);sp=sum(int(p['spatial'].sum()) for p in parts)
 arrays={key:torch.cat([p[key] for p in parts]) for key in parts[0] if key!='kinds'}
 kinds=sum((p['kinds'] for p in parts),[]);by_kind={}
 for kind in sorted(set(kinds)):
  mask=torch.tensor([k==kind for k in kinds]);spatial=mask&arrays['spatial'];count_choice=mask&arrays['count_choice']
  by_kind[kind]=dict(samples=int(mask.sum()),resource_accuracy=float(arrays['resource_correct'][mask].float().mean()),kind_accuracy=float(arrays['resource_kind_correct'][mask].float().mean()),count_choice_accuracy=float(arrays['count_correct'][count_choice].float().mean()) if count_choice.any() else None,cell_within2=float((arrays['cell_distance'][spatial]<=2).float().mean()) if spatial.any() else None)
 return dict(samples=n,resource_accuracy=sum(int(p['resource_correct'].sum()) for p in parts)/n,balanced_resource_accuracy=sum(v['resource_accuracy'] for v in by_kind.values())/len(by_kind),count_accuracy=sum(int(p['count_correct'].sum()) for p in parts)/n,cell_accuracy=sum(int((p['cell_correct']&p['spatial']).sum()) for p in parts)/max(1,sp),cell_within2=sum(int(((p['cell_distance']<=2)&p['spatial']).sum()) for p in parts)/max(1,sp),resource_nll=-sum(float(p['resource_logp'].sum()) for p in parts)/n,cell_nll=-sum(float(p['cell_logp'].sum()) for p in parts)/max(1,sp),by_kind=by_kind)

def fit(device='cuda:0',epochs=24,resume=False):
 OUT.mkdir(exist_ok=True)
 resume_path=max(OUT.glob('imitation-*.pt')) if resume else None
 model,state=load_model(device,torch.load(resume_path,map_location='cpu',weights_only=False) if resume else None);fixed=state['config']['fixed_attack'];cases=[torch.load(p,map_location='cpu',weights_only=False) for p in sorted(CORPUS.glob('case-*.pt'))];assert len(cases)==35 and all(c['split']=='train' for c in cases);steps=[c['steps'] for c in cases]
 from coc_battle.spatial import SCHEMA as current_schema,SIZE as current_size
 if any(s['observation'].get('schema_version')!=current_schema or s['observation']['grid'].shape[-1]!=current_size for c in cases for s in c['steps']):raise ValueError('Reference corpus uses old coordinate schema; regenerate references into a new run before training')
 for ss in steps:
  last=None
  for s in ss:
   o=s['observation'];clock=round(float(o['global'][2])*180/.016);o['control_age_seconds']=(clock-last)*.016 if last is not None else None
   if o['resources'][s['action']['resource']]['kind']!='wait':last=clock
   if TACTICAL_CONTEXT:
    from training.tactical_context import resource_context
    o['tactical_context_features']=resource_context(o)
 counts=Counter(s['observation']['resources'][s['action']['resource']]['kind'] for ss in steps for s in ss);weights={k:(sum(counts.values())/(len(counts)*v) if FIT_BALANCE=='kind' else 1.) for k,v in counts.items()};optimizer=torch.optim.Adam([dict(params=model.backbone.parameters(),lr=.0001),dict(params=model.combat.parameters(),lr=.0003)]);history=json.loads((OUT/'fit-history.json').read_text()) if resume else [];evaluations=json.loads((OUT/'evaluations.json').read_text()) if resume else [];start=time.monotonic()
 first_epoch=state['imitation_epoch'] if resume else 0
 if resume:optimizer.load_state_dict(state['imitation_optimizer'])
 save(OUT/'fit-protocol.json',dict(source=str(SOURCE),corpus=str(CORPUS),balance=FIT_BALANCE,wait_gate=WAIT_GATE,tactical_context=TACTICAL_CONTEXT,tactical_categories=TACTICAL_CATEGORIES,epochs=epochs,parameters=model.parameter_counts(),scope='Matched TRAIN-only tactical imitation; frozen full35TRAIN/8validation autonomous evaluation. No test data.'))
 records=[r for r in json.loads((ROOT/'th11-complete-catalog.json').read_text())['eligible'] if r['split'] in ('train','validation')]
 def metrics():
  result=[];model.eval()
  with torch.no_grad():
   for offset in range(0,len(steps),4):
    result.extend({k:v if isinstance(v,list) else v.detach().cpu() for k,v in p.items()} for p in imitation_windows(model.combat,steps[offset:offset+4]))
  return statistics(result)
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env,ProcessRollouts(EvaluationActor(model.combat,False),env,workers=24,max_batch=32,wait_seconds=.003,packed_observations=True,packed_trajectories=True,precompute_tactical_context=TACTICAL_CONTEXT) as pool:
  def evaluate(epoch):
   model.eval();rows=[];t=time.monotonic();save(OUT/'progress.json',dict(state='autonomous-evaluation',epoch=epoch,epochs=epochs,elapsed=time.monotonic()-start))
   for greedy in ((False,True) if epoch in (0,epochs) or os.environ.get('TACTICAL_GREEDY_ALL','1')=='1' else (False,)):
    pool.model.greedy=greedy;jobs={}
    for i,item in enumerate(records):
     s,_=task_from_record(item,810000+i);s['policy_wait_ticks']=state['config']['wait_ticks'];rng=torch.Generator(device=device).manual_seed(820000+i).get_state();jobs[pool.submit(s,fixed['profile'],fixed['plan'],version=epoch,layout_id=item['entry']['id'],label='autonomous-imitation-eval',inference_rng_state=rng)]=item
    for f in as_completed(jobs):
     item=jobs[f];e,_=f.result();assert not e['rejected_commands'];rows.append(dict(layout_id=item['entry']['id'],split=item['split'],greedy=greedy,**{k:e[k] for k in ['stars','damage','score','decisions']}))
   groups=[]
   for split in ['train','validation']:
    for greedy in [False,True]:
     rr=[r for r in rows if r['split']==split and r['greedy']==greedy]
     if not rr:continue
     groups.append(dict(split=split,greedy=greedy,cases=len(rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr),mean_damage=sum(r['damage'] for r in rr)/len(rr),mean_decisions=sum(r['decisions'] for r in rr)/len(rr)))
   save(OUT/f'evaluation-{epoch:03d}.json',dict(epoch=epoch,groups=groups,rows=rows,seconds=time.monotonic()-t));evaluations.append(dict(epoch=epoch,groups=groups));save(OUT/'evaluations.json',evaluations);print('evaluation',epoch,json.dumps(groups),flush=True)
  if not resume:
   initial=metrics();history.append(dict(epoch=0,seconds=0,**initial));save(OUT/'fit-history.json',history);evaluate(0)
  for epoch in range(first_epoch+1,epochs+1):
   model.train();order=list(range(len(steps)));random.Random(910000+epoch).shuffle(order);loss_sum=0.;batches=0;t=time.monotonic()
   for offset in range(0,len(order),4):
    batch=[steps[i] for i in order[offset:offset+4]];denom=sum(weights[s['observation']['resources'][s['action']['resource']]['kind']] for ss in batch for s in ss);optimizer.zero_grad(set_to_none=True)
    for p in imitation_windows(model.combat,batch,diagnostics=False):
     weight=model.combat._tensor([weights[k] for k in p['kinds']]);loss=(-(p['resource_logp']+p['count_logp']+p['cell_logp'])*weight).sum()/denom
     if not torch.isfinite(loss):raise RuntimeError('Nonfinite imitation loss')
     loss.backward();loss_sum+=float(loss.detach())
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();batches+=1
   row=dict(epoch=epoch,seconds=time.monotonic()-t,loss=loss_sum/batches);history.append(row);save(OUT/'fit-history.json',history);save(OUT/'progress.json',dict(state='fitting',epoch=epoch,epochs=epochs,elapsed=time.monotonic()-start,latest=row));print('fit',json.dumps(row),flush=True)
   if epoch in [4,12,24] or epoch==epochs:
    row.update(metrics());save(OUT/'fit-history.json',history);torch.save(dict(model=model.state_dict(),config=dict(state['config'],wait_gate=WAIT_GATE,tactical_context=TACTICAL_CONTEXT,tactical_categories=TACTICAL_CATEGORIES),version=epoch,imitation_epoch=epoch,imitation_optimizer=optimizer.state_dict(),scope='Tactical imitation research, not PPO policy version'),OUT/f'imitation-{epoch:03d}.pt');evaluate(epoch)
 save(OUT/'progress.json',dict(state='complete',history=history,evaluations=evaluations,elapsed_seconds=time.monotonic()-start))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['collect','fit'],required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--epochs',type=int,default=24);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(2026);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;collect() if a.stage=='collect' else fit(a.device,a.epochs,a.resume)
