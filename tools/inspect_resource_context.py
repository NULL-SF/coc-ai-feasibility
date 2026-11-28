"""Hold candidate encodings fixed to inspect state-dependent resource ranking."""
import json,pickle,math
from pathlib import Path
import torch
from collections import Counter
from training.spatial_models import SharedSpatialPolicy
from coc_battle.spatial import KINDS
OUT=Path('runs/strategy-diagnosis-20261119/real-layout-fit')
def main():
 torch.set_num_threads(1);selected=pickle.load((OUT/'teachers.pkl').open('rb'));base=torch.load('runs/layout-exploration-20261116/reward-D-full-validation-20261119/best.pt',map_location='cpu',weights_only=False);results=[]
 for name in ('initial','full-backbone','continued-full'):
  m=SharedSpatialPolicy().to('cuda:4');m.load_state_dict(base['model'] if name=='initial' else torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=False)['model']);maps=[]
  with torch.no_grad():
   for r in selected:
    resources=r['steps'][0]['observation']['resources'];head=m.combat
    items=head.item_encoder(torch.cat((m.backbone.type_embeddings(resources),head._tensor([v['features'] for v in resources])),-1));kinds=head._tensor([KINDS.index(v['kind']) for v in resources],torch.long);encoded=head.resource_encoder(torch.cat((items,head.kind_embedding(kinds)),-1));hidden=None;probs=[];actual_resource_nll=[]
    for s in r['steps']:
     d,value,hidden,aux=head.distributions(s['observation'],hidden)
     logits=head.resource_head(torch.cat((hidden.expand(len(resources),-1),encoded),-1)).squeeze(-1);probs.append(torch.softmax(logits,0))
     actual_resource_nll.append(float(-d.log_prob(torch.tensor(s['action']['resource'],device='cuda:4'))))
    probabilities=torch.stack(probs);winners=Counter(probabilities.argmax(1).cpu().tolist())
    maps.append(dict(th=r['case']['th'],states=len(probs),fixed_candidate_top_counts={str((resources[i]['kind'],resources[i]['type_id'])):n for i,n in winners.items()},dominant_top_fraction=max(winners.values())/len(probs),mean_probability_std_over_states=float(probabilities.std(0).mean()),actual_teacher_resource_nll=sum(actual_resource_nll)/len(actual_resource_nll)))
  results.append(dict(model=name,maps=maps));print(json.dumps(results[-1]),flush=True)
 (OUT/'resource-context.json').write_text(json.dumps(dict(scope='Hypothetical fixed initial candidates across observed native states; excludes changing legality to isolate hidden-state influence. This is a representation diagnostic, not a legal action replay.',results=results),indent=2))
if __name__=='__main__':main()
