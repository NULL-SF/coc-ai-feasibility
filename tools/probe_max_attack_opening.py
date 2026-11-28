"""Oracle opening diagnostics on demonstrably reachable max-level TRAIN maps.

No map IDs reach the policy. Public initial occupancy fingerprints associate
TRAIN programs only for this explicit oracle intervention. Neural production
policies never read these reference actions.
"""
import gzip,json,pickle,hashlib,time
from collections import Counter
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import as_completed
import torch,numpy as np
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
ROOT=Path('runs/attack-model-research-20261119-max')
def key(obs):return (round(float(obs['global'][0])*18),hashlib.sha256(np.asarray(obs['grid'][4:7],dtype=np.float32).tobytes()).hexdigest())
class OpeningActor:
 def __init__(self,model,teachers,mode):self.model=model;self.device=model.device;self.teachers=teachers;self.mode=mode;self.misses=Counter()
 @torch.no_grad()
 def act_batch(self,observations,hiddens=None,**kwargs):
  states=hiddens or [None]*len(observations);previous=[s[0] if s is not None else None for s in states];indices=[s[1] if s is not None else 0 for s in states];keys=[s[2] if s is not None else key(o) for s,o in zip(states,observations)];outputs=self.model.act_batch(observations,previous,greedy=True);result=[]
  for obs,index,k,prior,(action,lp,value,hidden) in zip(observations,indices,keys,previous,outputs):
   teacher=self.teachers[k];limit=0 if self.mode=='autonomous' else len(teacher['steps']) if self.mode=='all-resources' else 8
   if index<min(limit,len(teacher['steps'])):
    step=teacher['steps'][index];wanted=step['observation']['resources'][step['action']['resource']];options=[i for i,r in enumerate(obs['resources']) if (r['kind'],r['type_id'],r.get('source','army'))==(wanted['kind'],wanted['type_id'],wanted.get('source','army'))]
    if options and obs['resources'][options[0]]['count_mask'][step['action']['count_index']]:
     ri=options[0];r=obs['resources'][ri];candidate=dict(step['action'],resource=ri)
     if self.mode=='first8-full':
      if not r['spatial'] or r['position_mask'].flat[candidate['cell']]:action=candidate
      else:self.misses['cell_unavailable']+=1
     else:
      _,_,_,aux=self.model.distributions(obs,prior);cell,_=self.model.conditional(obs,ri,aux);action=dict(resource=ri,count_index=step['action']['count_index'])
      if cell is not None:action['cell']=int(cell.logits.argmax())
    else:self.misses['resource_or_count_unavailable']+=1
   result.append((action,0.,value,(hidden,index+1,k)))
  return result

def save(path,value):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)
def main():
 torch.set_num_threads(1);selected=[]
 for path in sorted((ROOT/'teachers32').glob('teacher-*.pkl.gz')):
  with gzip.open(path,'rb') as f:r=pickle.load(f)
  if r['episode']['stars']==3:selected.append(r)
 teachers={key(r['steps'][0]['observation']):r for r in selected};assert len(teachers)==len(selected);m=SharedSpatialPolicy().to('cuda:2');m.load_state_dict(torch.load('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt',map_location='cpu',weights_only=False)['model']);rows=[];actors={};began=time.monotonic()
 save(ROOT/'max-opening-protocol.json',dict(hypothesis='Compare autonomous decisions against a winning opening, isolating resource/count sequencing from spatial choices before allocating a larger backbone.',maps=len(selected),split='TRAIN only',attack_levels='Fresh maximum-level native teacher states; unchanged army and defense',modes=['autonomous','first8-resources','first8-full','all-resources'],scope='Diagnostic oracle substitution, not student performance. Native full-program reachability was verified separately. Illegal teacher resource/count/cell substitutions fall back to the actual policy and are counted. A successful opening can help through both a better state and a coherent plan; this is not proof of a particular neural architecture.'))
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pending={}
  for mode in ('autonomous','first8-resources','first8-full','all-resources'):
   actor=OpeningActor(m.combat,teachers,mode);actors[mode]=actor;pool=stack.enter_context(ProcessRollouts(actor,env,workers=3,packed_observations=True,max_batch=32,wait_seconds=.003))
   for r in selected:
    c=r['case'];f=pool.submit(c['scenario'],c['profile'],r['episode']['plan'],version=0,layout_id=c['entry']['id'],label='max-opening-diagnostic');pending[f]=(mode,c)
  for f in as_completed(pending):
   mode,c=pending[f];e,_=f.result();row=dict(mode=mode,layout_id=c['entry']['id'],th=c['profile']['townhall_level'],**{k:e[k] for k in ('stars','damage','decisions','rejected_commands')});rows.append(row);save(ROOT/'max-opening-results.json',rows);print(json.dumps(row),flush=True)
 summary=[]
 for mode,actor in actors.items():
  rr=[r for r in rows if r['mode']==mode];summary.append(dict(mode=mode,cases=len(rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr),mean_stars=sum(r['stars'] for r in rr)/len(rr),substitution_misses=dict(actor.misses)))
 save(ROOT/'max-opening-summary.json',dict(results=summary,elapsed_seconds=time.monotonic()-began));print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
