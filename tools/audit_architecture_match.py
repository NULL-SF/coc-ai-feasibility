"""Verify common checkpoint produces matching initial real policy outputs."""
import json,pickle,hashlib
from pathlib import Path
import torch
from training.spatial_models import SharedSpatialPolicy
from training.model_initialization import initialize_baseline_residual

def main():
 torch.set_num_threads(1)
 source=Path('runs/layout-exploration-20261116/long-gru/best.pt');state=torch.load(source,map_location='cpu',weights_only=False)
 with open('runs/architecture-understanding-20261119/dataset.pkl','rb') as f:rows=pickle.load(f)
 baseline=SharedSpatialPolicy();baseline.load_state_dict(state['model']);result=[]
 with torch.no_grad():
  references=[]
  for row in rows:
   obs=row['observation'];r,v,h,aux=baseline.combat.distributions(obs);cell,count=baseline.combat.conditional(obs,row['resource'],aux)
   references.append((r.logits,v,h,cell.logits,count.logits))
  for architecture,resource in [('baseline',False),('baseline',True),('grid-attention',False),('grid-attention',True)]:
   model=SharedSpatialPolicy(architecture=architecture,resource_map_attention=resource)
   initialize_baseline_residual(model,state['model']);error=0.
   for row,reference in zip(rows,references):
    obs=row['observation'];r,v,h,aux=model.combat.distributions(obs);cell,count=model.combat.conditional(obs,row['resource'],aux)
    values=(r.logits,v,h,cell.logits,count.logits)
    for a,b in zip(values,reference):
     error=max(error,float((a-b).abs().max()));torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
   result.append(dict(architecture=architecture,resource_map_attention=resource,cases=len(rows),max_abs_difference=error,parameters=model.parameter_counts()))
 output=dict(passed=True,checkpoint=str(source),checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),checkpoint_version=state['version'],scope='Actual combat resource/cell/count distributions, hidden state and value across 36 native observations; draft shares copied weights and unchanged phase head',reports=result)
 Path('runs/architecture-match-20261119/initial-policy-audit.json').write_text(json.dumps(output,indent=2));print(json.dumps(output),flush=True)
if __name__=='__main__':main()
