"""Actual TH18 TRAIN layout input, frozen v3 forward + replay backward budget."""
import json
from pathlib import Path
import sys
import time
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.layout_tasks import task_from_record,permanent_attack_profile
from coc_battle.unified_draft import UnifiedDraft
from training.unified_v3_policy import UnifiedV3Policy
from training.unified_transport import prepare,restore


def main():
    torch.set_num_threads(1);torch.manual_seed(6)
    out=ROOT/'runs/network-v3-audit-20261123'
    catalog=json.loads((ROOT/'runs/full-attack-coverage-20261122/catalog-permanent.json').read_text())
    item=next(t for t in catalog['eligible'] if t['split']=='train' and t['entry']['townhall']==18)
    scenario,_=task_from_record(item,6)
    o=UnifiedDraft(scenario,permanent_attack_profile(18)).observation()
    model=UnifiedV3Policy().to('cuda:2')
    results=[]
    for i in range(2):
        torch.cuda.synchronize(model.device);t=time.perf_counter()
        a,lp,_,_=model.act(o,generator=torch.Generator(device=model.device).manual_seed(6))
        torch.cuda.synchronize(model.device);results.append(time.perf_counter()-t)
    packed=restore(prepare(o,{},wire=True),{})
    torch.cuda.reset_peak_memory_stats(model.device);t=time.perf_counter()
    actual,_,ent=model.evaluate_batch([packed],[a]);error=abs(float(actual.detach())-lp)
    (-actual.mean()).backward();torch.cuda.synchronize(model.device)
    assert error<1e-3 and torch.isfinite(ent).all()
    report=dict(passed=True,layout_id=item['entry']['id'],split=item['split'],townhall=18,
                input=model.backbone.last_layout,forward_seconds=results,forward_backward_seconds=time.perf_counter()-t,
                replay_error=error,peak_allocated_bytes=torch.cuda.max_memory_allocated(model.device),
                scope='actual TH18 TRAIN layout draft with all eligible resources; single-observation forward/backward; shared GPU load; not rollout throughput')
    (out/'real-th18-scene.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
