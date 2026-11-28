"""Matched spatial-readout capacity diagnostic; no production model changes."""
import copy,gzip,json,pickle,time,math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from tools.probe_resource_sequence_learning import cache
from tools.probe_existing_head_fit import Decoder
from training.spatial_models import SharedSpatialPolicy
ROOT=Path('runs/strategy-diagnosis-20261119/curriculum32')
def main():
 torch.set_num_threads(1);device='cuda:2';source=ROOT/'existing-head-student.pt';teachers=[]
 for path in sorted(ROOT.glob('teacher-*.pkl.gz')):
  with gzip.open(path,'rb') as f:r=pickle.load(f)
  if r['episode']['stars']==3:teachers.append(r)
 data=cache(teachers,device,source_path=source);model=SharedSpatialPolicy().to(device);model.load_state_dict(torch.load(source,map_location='cpu',weights_only=False)['model']);base=Decoder(model.combat).to(device)
 h=data['dynamic'][data['owners'],data['times']];selected=torch.cat((h,data['encoded'][torch.arange(len(h),device=device),data['resource']]),-1).detach();maps=data['maps'];mask=data['spatial'].bool();lengths=torch.tensor([len(r['steps']) for r in teachers],device=device);weights=1/(len(teachers)*lengths[data['owners']]);curves={}
 for variant in ('linear-continued','nonlinear-residual'):
  torch.manual_seed(831);query=copy.deepcopy(base.cell_query);bias=copy.deepcopy(base.cell_bias);residual=nn.Sequential(nn.Linear(selected.shape[-1],128),nn.SiLU(),nn.Linear(128,64)).to(device)
  nn.init.zeros_(residual[-1].weight);nn.init.zeros_(residual[-1].bias)
  params=list(query.parameters())+list(bias.parameters())+(list(residual.parameters()) if variant=='nonlinear-residual' else []);opt=torch.optim.Adam(params,lr=1e-3);curve=[]
  for epoch in range(2001):
   q=query(selected)
   if variant=='nonlinear-residual':q=q+residual(selected)
   logits=torch.einsum('nck,nc->nk',maps,q)/math.sqrt(64)+(maps*bias.weight.reshape(1,64,1)).sum(1)+bias.bias[0];logits=logits.masked_fill(~data['cell_mask'],-1e9);nll=F.cross_entropy(logits,data['cell'],reduction='none');loss=(nll*data['spatial']*weights).sum()
   if epoch%100==0:
    curve.append(dict(epoch=epoch,cell_nll=float(loss.detach()),spatial_exact_accuracy=float((logits.argmax(1)[mask]==data['cell'][mask]).float().mean())));print(variant,curve[-1],flush=True)
   if epoch==2000:break
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
  curves[variant]=curve
  torch.save(dict(query=query.cpu().state_dict(),bias=bias.cpu().state_dict(),residual=residual.cpu().state_dict(),scope='Offline teacher-state spatial capacity diagnostic, not deployed'),ROOT/(variant+'-cell.pt'))
 result=dict(scope='Matched frozen teacher-state spatial capacity, not native success rate or proof of generalization',source=str(source),maps=len(teachers),budget='2000 additional passes, Adam1e-3, identical inputs, cell loss only',curves=curves)
 (ROOT/'cell-capacity.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
