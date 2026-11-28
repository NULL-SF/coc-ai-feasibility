"""Opening component substitution: known resource/count versus learned cells."""
import json,pickle,torch
from contextlib import ExitStack
from tools.probe_teacher_prefix import OUT
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
class ResourceOpeningActor:
 def __init__(self,model,teachers,limit=8):self.model=model;self.device=model.device;self.teachers=teachers;self.limit=limit;self.unavailable={}
 @torch.no_grad()
 def act_batch(self,observations,hiddens=None,**kwargs):
  hiddens=hiddens or [None]*len(observations);previous=[h[0] if h else None for h in hiddens];indices=[h[1] if h else 0 for h in hiddens];outputs=self.model.act_batch(observations,previous,greedy=True);results=[]
  for obs,index,oldhidden,(action,lp,value,hidden) in zip(observations,indices,previous,outputs):
   th=round(float(obs['global'][0])*18)
   if index<(len(self.teachers[th]['steps']) if self.limit=='all' else self.limit):
    th=round(float(obs['global'][0])*18);teacher=self.teachers[th]['steps'][index];tr=teacher['observation']['resources'][teacher['action']['resource']]
    options=[i for i,r in enumerate(obs['resources']) if r['kind']==tr['kind'] and r['type_id']==tr['type_id'] and r.get('source','army')==tr.get('source','army')]
    if options and obs['resources'][options[0]]['count_mask'][teacher['action']['count_index']]:
     ri=options[0];_,_,_,aux=self.model.distributions(obs,oldhidden);cell,count=self.model.conditional(obs,ri,aux);action=dict(resource=ri,count_index=teacher['action']['count_index'])
     if cell is not None:action['cell']=int(cell.logits.argmax())
    else:self.unavailable[th]=self.unavailable.get(th,0)+1
   results.append((action,0.,value,(hidden,index+1)))
  return results

def main():
 torch.set_num_threads(1);selected=pickle.load((OUT/'teachers.pkl').open('rb'));teachers={r['case']['th']:r for r in selected};m=SharedSpatialPolicy().to('cuda:0');m.load_state_dict(torch.load(OUT/'continued-full.pt',map_location='cpu',weights_only=False)['model']);rows=[]
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pool=stack.enter_context(ProcessRollouts(ResourceOpeningActor(m.combat,teachers,limit='all'),env,workers=4,packed_observations=True,max_batch=32,wait_seconds=.003));jobs=[]
  for r in selected:
   c=r['case'];f=pool.submit(c['scenario'],c['profile'],c['plan'],version=0,layout_id=c['train_id'],label='opening-resource-substitution');jobs.append((c,f))
  for c,f in jobs:
   e,_=f.result();r=dict(mode='teacher-resource-count-model-cells-full',th=c['th'],**{k:e[k] for k in ('layout_id','stars','damage','remaining','decisions','rejected_commands')});rows.append(r);(OUT/'resource-sequence-oracle.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
 (OUT/'resource-sequence-oracle-complete.json').write_text(json.dumps(dict(complete=True,cases=len(rows),scope='Four TRAIN maps; all recorded resource/count choices taken from native winning trace, cells chosen by existing learned decoder. Thereafter existing greedy controller. Compare full teacher prefix and fully autonomous controller. Diagnostic oracle, not inference model performance.'),indent=2))
if __name__=='__main__':main()
