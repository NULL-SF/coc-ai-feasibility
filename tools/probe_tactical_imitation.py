"""Per-action diagnostics on fixed TRAIN teacher states, not autonomous win rate."""
import argparse,json
from pathlib import Path
import torch
from training.spatial_models import SharedSpatialPolicy
from training.attack_imitation import imitation_windows
from tools.explore_tactical_control import statistics,OUT,SOURCE

def main():
 p=argparse.ArgumentParser();p.add_argument('--epochs',default='0,4,12,24');a=p.parse_args();torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 cases=[torch.load(p,map_location='cpu',weights_only=False) for p in sorted((OUT/'corpus').glob('case-*.pt'))];rows=[]
 for epoch in map(int,a.epochs.split(',')):
  path=SOURCE if epoch==0 else OUT/f'imitation-{epoch:03d}.pt';state=torch.load(path,map_location='cpu',weights_only=False);m=SharedSpatialPolicy(recurrent=True).to('cuda:2').eval();m.load_state_dict(state['model']);parts=[]
  with torch.no_grad():
   for offset in range(0,len(cases),4):
    parts.extend({k:v if isinstance(v,list) else v.detach().cpu() for k,v in p.items()} for p in imitation_windows(m.combat,[c['steps'] for c in cases[offset:offset+4]]))
  row=dict(epoch=epoch,**statistics(parts));rows.append(row);print(json.dumps(row),flush=True)
 (OUT/'component-probes.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
