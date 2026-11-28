"""Load the delivered corrected V2 in an isolated process/import context."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))

def load_policy(device='cpu',checkpoint=None):
    import torch
    from training.unified_run import configure_precision
    from training.unified_policy import policy_from_manifest
    import training.unified_policy as implementation
    if not Path(implementation.__file__).resolve().is_relative_to(ROOT/'runtime'):
        raise RuntimeError('Another training package was imported first; use a fresh Python process')
    configure_precision('fp32')
    saved=torch.load(checkpoint or ROOT/'checkpoints/policy.pt',map_location='cpu',weights_only=False)
    model=policy_from_manifest(saved['manifest'])
    model.load_state_dict(saved['model'],strict=True)
    model=model.to(device).eval();model.compute_precision='fp32'
    return model

def prepare(observation):
    from training.unified_transport import prepare as numeric_prepare
    return numeric_prepare(observation)

if __name__=='__main__':
    import argparse,json,torch
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',default='cpu');a=p.parse_args()
    torch.set_num_threads(1);m=load_policy(a.device)
    print(json.dumps({'release':ROOT.name,'parameters':sum(p.numel() for p in m.parameters()),'device':str(m.device),'checkpoint':str(ROOT/'checkpoints/policy.pt'),'loaded':True}))
