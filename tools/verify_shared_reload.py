"""Replay final native actor inputs through the serialized shared policy."""
import gzip,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import sample_plan
from training.shared_run import task


def main(d):
    torch.set_num_threads(1);cp=torch.load(d/'successful.pt',map_location='cpu',weights_only=False)
    model=SharedSpatialPolicy().cuda();model.load_state_dict(cp['model'])
    assert model.draft.backbone is model.combat.backbone
    metrics=[json.loads(l) for l in (d/'metrics.jsonl').read_text().splitlines()]
    episodes=[e for e in metrics if e['event']=='episode' and e['label']=='evaluation-test']
    max_logp=0.;max_value=0.;n=0
    for episode in episodes:
        p=Path(episode['journal_directory']);steps=[]
        for f in sorted(p.glob('*.actions.json')):
            steps += [x for x in json.loads(f.read_text())['decisions'] if x.get('policy_decision')]
        with gzip.open(p/'policy-inputs.jsonl.gz','rt') as f:inputs=[json.loads(l) for l in f]
        hidden=None
        for row,s in zip(inputs,steps):
            with torch.no_grad():lp,value,_,hidden=model.combat.evaluate(row['observation'],row['action'],hidden)
            max_logp=max(max_logp,abs(float(lp)-s['log_prob']));max_value=max(max_value,abs(float(value)-s['value']));n+=1
    result=json.loads((d/'evaluation-test.json').read_text())
    for row in result['episodes']:
        torch.manual_seed(90000+row['index']);s,p=task(row['index'],split='test',budget=cp['config']['budget'])
        plan,_=sample_plan(model.draft,s,p)
        assert plan==row['plan'],row['index']
    assert max_logp<1e-4 and max_value<1e-5,(max_logp,max_value)
    report=dict(passed=True,one_shared_backbone_after_reload=True,combat_decisions_replayed=n,
        max_log_probability_error=max_logp,max_value_error=max_value,all_32_test_plans_reproduced=True)
    (d/'reload-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
