"""Fresh native battles for the matched spatial-capacity intervention."""
import gzip,pickle,json
from contextlib import ExitStack
import torch
from torch import nn
from training.spatial_models import SharedSpatialPolicy
from training.process_rollout import ProcessRollouts
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.probe_existing_head_fit import Actor
from tools.probe_curriculum_cell_capacity import ROOT
class ResidualQuery(nn.Module):
 def __init__(self,base,residual):super().__init__();self.base=base;self.residual=residual
 def forward(self,x):return self.base(x)+self.residual(x)
def main():
 torch.set_num_threads(1);assets=[];rows=[]
 for path in sorted(ROOT.glob('teacher-*.pkl.gz')):
  with gzip.open(path,'rb') as f:assets.append(pickle.load(f))
 for variant in ('linear-continued','nonlinear-residual'):
  model=SharedSpatialPolicy().to('cuda:2');model.load_state_dict(torch.load(ROOT/'existing-head-student.pt',map_location='cpu',weights_only=False)['model']);cell=torch.load(ROOT/(variant+'-cell.pt'),map_location='cpu',weights_only=False);model.combat.cell_query.load_state_dict(cell['query']);model.combat.cell_bias.load_state_dict(cell['bias'])
  if variant=='nonlinear-residual':
   residual=nn.Sequential(nn.Linear(384,128),nn.SiLU(),nn.Linear(128,64)).to('cuda:2');residual.load_state_dict(cell['residual']);model.combat.cell_query=ResidualQuery(model.combat.cell_query,residual)
  actor=Actor(model.combat)
  with ExitStack() as stack:
   service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pool=stack.enter_context(ProcessRollouts(actor,env,workers=10,packed_observations=True,max_batch=32,wait_seconds=.003))
   for mode in ('greedy','sampled'):
    actor.greedy=mode=='greedy';jobs=[]
    for record in assets:
     c=record['case'];rng=torch.Generator(device='cuda:2').manual_seed(570000+c['index']).get_state();f=pool.submit(c['scenario'],c['profile'],record['episode']['plan'],version=0,layout_id=c['entry']['id'],label='matched-cell-capacity',inference_rng_state=rng);jobs.append((record,f))
    for record,f in jobs:
     e,_=f.result();c=record['case'];row=dict(variant=variant,mode=mode,index=c['index'],layout_id=c['entry']['id'],th=c['profile']['townhall_level'],teacher_stars=record['episode']['stars'],**{k:e[k] for k in ('stars','damage','remaining','score','rejected_commands')});rows.append(row);(ROOT/'cell-native-evaluation.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
 summary=[]
 for variant in ('linear-continued','nonlinear-residual'):
  for mode in ('greedy','sampled'):
   rr=[r for r in rows if r['variant']==variant and r['mode']==mode];known=[r for r in rr if r['teacher_stars']==3];summary.append(dict(variant=variant,mode=mode,cases=len(rr),mean_stars=sum(r['stars'] for r in rr)/len(rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr),known_reachable_three_star_rate=sum(r['stars']==3 for r in known)/len(known)))
 (ROOT/'cell-native-summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
