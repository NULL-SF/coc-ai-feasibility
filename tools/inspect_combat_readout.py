"""Decompose action uncertainty on recorded native teacher states."""
import json,pickle,math
from pathlib import Path
import torch,numpy as np
from training.spatial_models import SharedSpatialPolicy
OUT=Path('runs/strategy-diagnosis-20261119/real-layout-fit')

def main():
 torch.set_num_threads(1);selected=pickle.load((OUT/'teachers.pkl').open('rb'));source=torch.load('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt',map_location='cpu',weights_only=False);results=[]
 for name in ('initial','frozen-backbone','full-backbone'):
  model=SharedSpatialPolicy().to('cuda:4');model.load_state_dict(source['model'] if name=='initial' else torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=False)['model']);rows=[]
  with torch.no_grad():
   for trajectory in selected:
    hidden=None
    for step in trajectory['steps']:
     obs=step['observation'];a=step['action'];resource,value,hidden,aux=model.combat.distributions(obs,hidden);cell,count=model.combat.conditional(obs,a['resource'],aux)
     row=dict(resource_nll=-float(resource.log_prob(torch.tensor(a['resource'],device='cuda:4'))),count_nll=-float(count.log_prob(torch.tensor(a['count_index'],device='cuda:4'))),cell_nll=0.)
     if cell is not None:
      r=obs['resources'][a['resource']];legal=int(np.asarray(r['position_mask']).sum());row.update(cell_nll=-float(cell.log_prob(torch.tensor(a['cell'],device='cuda:4'))),cell_entropy_normalized=float(cell.entropy())/max(1e-9,math.log(legal)),cell_max_probability=float(cell.probs.max()),cell_kl_from_uniform=math.log(legal)-float(cell.entropy()))
     rows.append(row)
  summary={k:float(np.mean([r[k] for r in rows if k in r])) for k in rows[0]}
  for key in ('cell_entropy_normalized','cell_max_probability','cell_kl_from_uniform'):summary[key]=float(np.mean([r[key] for r in rows if key in r]))
  results.append(dict(model=name,states=len(rows),**summary));print(results[-1],flush=True)
 (OUT/'readout-diagnostics.json').write_text(json.dumps(dict(scope='Teacher states on four original TRAIN maps; uncertainty diagnostics, not standalone evidence of optimal tactical choices',results=results),indent=2))
if __name__=='__main__':main()
