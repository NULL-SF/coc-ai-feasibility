"""Teacher-prefix intervention to distinguish fitting from closed-loop recovery."""
import json,pickle,torch
from pathlib import Path
from contextlib import ExitStack
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.probe_real_layout_learning import OUT
class PrefixActor:
 def __init__(self,model,teachers,prefix):self.model=model;self.device=model.device;self.teachers=teachers;self.prefix=prefix
 def act_batch(self,observations,hiddens=None,**kwargs):
  hiddens=hiddens or [None]*len(observations);previous=[h[0] if h else None for h in hiddens];indices=[h[1] if h else 0 for h in hiddens]
  outputs=self.model.act_batch(observations,previous,greedy=True);result=[]
  for obs,index,(action,lp,value,hidden) in zip(observations,indices,outputs):
   th=round(float(obs['global'][0])*18);steps=self.teachers[th]['steps'];n=len(steps) if self.prefix=='all' else self.prefix
   if index<min(n,len(steps)):
    teacher=steps[index];r=teacher['observation']['resources'][teacher['action']['resource']]
    options=[i for i,current in enumerate(obs['resources']) if current['kind']==r['kind'] and current['type_id']==r['type_id'] and current.get('source','army')==r.get('source','army')]
    if not options:raise RuntimeError(f'Teacher action unavailable at TH{th} index{index}: {r}')
    action=dict(teacher['action'],resource=options[0]);current=obs['resources'][options[0]]
    if not current['count_mask'][action['count_index']]:raise RuntimeError('Teacher count no longer legal')
    if current['spatial']:
     y,x=divmod(action['cell'],48)
     if not current['position_mask'][y,x]:raise RuntimeError('Teacher cell no longer legal')
   result.append((action,0.,value,(hidden,index+1)))
  return result

def main():
 torch.set_num_threads(1);rows=pickle.load((OUT/'teachers.pkl').open('rb'));teachers={r['case']['th']:r for r in rows};state=torch.load(OUT/'continued-full.pt',map_location='cpu',weights_only=False);results=[]
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));jobs=[]
  for prefix in (8,16,'all'):
   m=SharedSpatialPolicy().to('cuda:0');m.load_state_dict(state['model']);pool=stack.enter_context(ProcessRollouts(PrefixActor(m.combat,teachers,prefix),env,workers=4,packed_observations=True,max_batch=32,wait_seconds=.003))
   for row in rows:
    c=row['case'];f=pool.submit(c['scenario'],c['profile'],c['plan'],version=0,layout_id=c['train_id'],label='teacher-prefix-diagnostic');jobs.append((prefix,c,f))
  for prefix,c,f in jobs:
   e,_=f.result();r=dict(prefix=prefix,th=c['th'],**{k:e[k] for k in ('layout_id','stars','damage','remaining','decisions','rejected_commands')});results.append(r);(OUT/'prefix-evaluation.json').write_text(json.dumps(results,indent=2));print(json.dumps(r),flush=True)
 (OUT/'prefix-complete.json').write_text(json.dumps(dict(complete=True,cases=len(results),scope='Four TRAIN maps only; diagnostic teacher actions are never used at production inference. All-prefix checks native reproducibility; shorter prefixes test autonomous continuation under the 360-pass existing architecture.'),indent=2))
if __name__=='__main__':main()
