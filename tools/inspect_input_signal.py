"""Measure static-catalog dilution and hidden-state variation on native states."""
import json,pickle,torch,numpy as np
from pathlib import Path
from training.spatial_models import SharedSpatialPolicy
from tools.probe_real_layout_learning import OUT

def main():
 torch.set_num_threads(1);teachers=pickle.load((OUT/'teachers.pkl').open('rb'));source=torch.load('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt',map_location='cpu',weights_only=False);report=[]
 for name in ('initial','continued-full'):
  m=SharedSpatialPolicy().to('cuda:4');m.load_state_dict(source['model'] if name=='initial' else torch.load(OUT/'continued-full.pt',map_location='cpu',weights_only=False)['model']);rows=[]
  with torch.no_grad():
   for t in teachers:
    vectors=[];states=[];static_ratios=[];static_counts=[];saturation=[];h=None
    for s in t['steps']:
     o=s['observation'];inv=m.backbone._encode_inventory_batch([o])[0];static=dict(o,items=[r for r in o['items'] if r.get('source')!='defender' and not r.get('selected') and not r.get('remaining')]);unselected=m.backbone._encode_inventory_batch([static])[0]
     vectors.append(inv);static_ratios.append(float(unselected.norm()/inv.norm().clamp_min(1e-9)));static_counts.append(len(static['items'])/len(o['items']))
     h,_,_=m.combat.encode(o,h);states.append(h[0]);saturation.append(float((h.abs()>.98).float().mean()))
    v=torch.stack(vectors);h=torch.stack(states);rows.append(dict(th=t['case']['th'],mean_unselected_item_fraction=float(np.mean(static_counts)),mean_unselected_inventory_norm_fraction=float(np.mean(static_ratios)),inventory_temporal_std_over_mean_norm=float(v.std(0).norm()/v.mean(0).norm()),hidden_temporal_std_over_mean_norm=float(h.std(0).norm()/h.mean(0).norm()),mean_hidden_saturation_above_098=float(np.mean(saturation))))
  report.append(dict(model=name,maps=rows));print(json.dumps(report[-1]),flush=True)
 (OUT/'input-signal.json').write_text(json.dumps(dict(scope='Within-map measurements across recorded teacher states. Norm ratios characterize scaling, not a proof of information loss or architectural impossibility.',results=report),indent=2))
if __name__=='__main__':main()
