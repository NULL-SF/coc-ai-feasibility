"""TRAIN-only native component interventions after a fixed-army model is fitted."""
import argparse,json,time,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch,numpy as np
from coc_battle import HeadlessBattle
from training.layout_tasks import task_from_record
from training.layout_rollout import episode
from training.spatial_models import SharedSpatialPolicy
from tools.host_bionic_service import HostBionicService
from tools.explore_tactical_control import RotatedTemplate
from original_data_catalog import record
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
def teacher_cell(o,r,k):
 # Same spatial rule as the reference, conditioned on the model's chosen resource.
 rows=[]
 for e in o['entities']:
  x,y=e['position']
  for _ in range(k):x,y=y,48-x
  rows.append(dict(e,position=[x,y]))
 friendly=[e for e in rows if e['category']=='unit' and e['team']==0 and e.get('hp',0)>0];buildings=[e for e in rows if e['category']=='building' and e['type_id']!=1000010 and (e['hp'] is None or e['hp']>0)]
 center=np.mean([e['position'] for e in buildings],axis=0) if buildings else np.array([24.,24.])
 if r['kind']=='spell':
  name=record('spells',r['type_id'])['name']
  if name in ('Healing','Rage','Haste','Invisibility','Clone') and friendly:center=np.mean([e['position'] for e in friendly],axis=0)
  elif buildings:
   if friendly:
    fc=np.mean([e['position'] for e in friendly],axis=0);center=np.array(min(buildings,key=lambda e:np.linalg.norm(np.array(e['position'])-fc))['position'])
   else:center=np.array(buildings[0]['position'])
  target=center
 else:
  tick=int(float(o['global'][2])*180/.016);target=np.array([center[0]-12,center[1]+((tick//8)%5-2)*1.5])
 ys,xs=np.nonzero(np.rot90(r['position_mask'],k));j=np.argmin((xs+.5-target[0])**2+(ys+.5-target[1])**2);x,y=int(xs[j]),int(ys[j])
 for _ in range(k):x,y=47-y,x
 return y*48+x
class Actor:
 def __init__(self,model,k,mode):self.model=model;self.template=RotatedTemplate(model,k);self.k=k;self.mode=mode
 @torch.no_grad()
 def act(self,o,h=None):
  if self.mode=='teacher':return self.template.act_batch([o],[h])[0]
  if self.mode=='teacher-order':
   action=self.template.act_batch([o],[h])[0][0];_,value,h,aux=self.model.distributions(o,h);cell,_=self.model.conditional(o,action['resource'],aux)
   if cell is not None:action=dict(action,cell=int(cell.sample()))
   return action,0.,float(value),h
  action,lp,value,h=self.model.act(o,h)
  if self.mode=='teacher-position':
   r=o['resources'][action['resource']]
   if r['spatial']:action=dict(action,cell=teacher_cell(o,r,self.k))
  return action,lp,value,h
MODEL=None;ENV=None;STATE=None
def init(source,devices):
 global MODEL,ENV,STATE
 from multiprocessing.util import Finalize
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 device=devices.get();STATE=torch.load(source,map_location='cpu',weights_only=False);cfg=STATE['config'];MODEL=SharedSpatialPolicy(recurrent=True,wait_gate=cfg.get('wait_gate',False),tactical_context=cfg.get('tactical_context',False),tactical_categories=cfg.get('tactical_categories',False)).to(device).eval();MODEL.load_state_dict(STATE['model']);svc=HostBionicService();svc.__enter__();ENV=HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True,max_resident_episodes=96);ENV.__enter__()
 def close():
  try:ENV.close()
  finally:svc.__exit__(None,None,None)
 Finalize(None,close,exitpriority=10)
def work(job):
 index,item,k,mode=job;torch.manual_seed(1310000+index);s,_=task_from_record(item,1300000+index);s['policy_wait_ticks']=STATE['config']['wait_ticks'];fixed=STATE['config']['fixed_attack'];e,_=episode(ENV,s,fixed['profile'],fixed['plan'],Actor(MODEL.combat,k,mode),version=STATE['version'],layout_id=item['entry']['id'],label='train-component-intervention');assert not e['rejected_commands'];return dict(mode=mode,layout_id=item['entry']['id'],entry_rotation=k,**{key:e[key] for key in ['stars','damage','score','decisions','rejected_commands']})
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',required=True);a=p.parse_args();out=ROOT/a.output;out.mkdir(exist_ok=False);records=[r for r in json.loads((ROOT/'th11-complete-catalog.json').read_text())['eligible'] if r['split']=='train'];ref=json.loads((ROOT/'tactical-control-study/reference-summary.json').read_text());rotations={r['layout_id']:r['rotation'] for r in ref['selected']};context=multiprocessing.get_context('spawn');devices=context.Queue()
 for device in ['cuda:0','cuda:2','cuda:3','cuda:4']:devices.put(device)
 jobs=[(i,r,rotations[r['entry']['id']],mode) for mode in ['policy','teacher-position','teacher-order','teacher'] for i,r in enumerate(records)];rows=[];start=time.monotonic()
 (out/'protocol.json').write_text(json.dumps(dict(checkpoint=str(a.checkpoint),scope='All35TRAIN only. Same fixed army and original CPU engine. Public-state teacher uses each training layout selected reference entry rotation. Replace only spatial positions, or resource/count/wait control; run whole real battles. Common scenario/action seeds, but interventions change RNG consumption and subsequent states. No gradients or validation/test input.',modes=['policy','teacher-position','teacher-order','teacher']),indent=2))
 with ProcessPoolExecutor(max_workers=4,mp_context=context,initializer=init,initargs=(a.checkpoint,devices)) as pool:
  for f in as_completed([pool.submit(work,j) for j in jobs]):rows.append(f.result());(out/'progress.json').write_text(json.dumps(dict(completed=len(rows),total=len(jobs),seconds=time.monotonic()-start)))
 groups=[]
 for mode in ['policy','teacher-position','teacher-order','teacher']:
  rr=[r for r in rows if r['mode']==mode];groups.append(dict(mode=mode,cases=len(rr),three_stars=sum(r['stars']==3 for r in rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr),mean_damage=sum(r['damage'] for r in rr)/len(rr),mean_decisions=sum(r['decisions'] for r in rr)/len(rr)))
 (out/'results.json').write_text(json.dumps(rows,indent=2));summary=dict(state='complete',groups=groups,seconds=time.monotonic()-start);(out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'progress.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
