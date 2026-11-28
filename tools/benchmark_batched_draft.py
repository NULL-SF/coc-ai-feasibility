"""Compare batched legal planning with independent planning on original layouts."""
import argparse,json,time
from pathlib import Path
import torch
from training.layout_tasks import task_from_record
from training.spatial_draft import sample_plan,sample_plans
from training.spatial_models import SharedSpatialPolicy

def main(root,device):
    torch.set_num_threads(1);torch.manual_seed(17);torch.backends.cudnn.allow_tf32=False
    catalog=json.loads((root/'catalog.json').read_text())
    rows=[r for r in catalog['eligible'] if r['split']=='train'][:16]
    tasks=[task_from_record(row,200000+i) for i,row in enumerate(rows)]
    reports=[]
    for recurrent in (False,True):
        model=SharedSpatialPolicy(recurrent=recurrent).to(device)
        options=dict(greedy=True,minimum_army_fraction=.8)
        sample_plans(model.draft,tasks[:2],**options)
        torch.cuda.synchronize(device);begin=time.perf_counter()
        reference=[sample_plan(model.draft,*task,**options) for task in tasks]
        torch.cuda.synchronize(device);scalar=time.perf_counter()-begin
        begin=time.perf_counter();uncached=sample_plans(model.draft,tasks,**options)
        torch.cuda.synchronize(device);recompute=time.perf_counter()-begin
        begin=time.perf_counter();actual=sample_plans(model.draft,tasks,cache_features=True,**options)
        torch.cuda.synchronize(device);batch=time.perf_counter()-begin
        error=0.
        for (plan,steps),(want,refs) in zip(actual,reference):
            assert plan==want
            assert [s['action'] for s in steps]==[s['action'] for s in refs]
            for step,ref in zip(steps,refs):
                error=max(error,abs(step['log_prob']-ref['log_prob']),abs(step['value']-ref['value']))
        assert error<.001
        reports.append(dict(recurrent=recurrent,cases=len(tasks),scalar_seconds=scalar,batch_seconds=batch,batch_recompute_seconds=recompute,static_cache_speedup=recompute/batch,speedup=scalar/batch,max_error=error,identical_plans=True))
    result=dict(passed=True,cached_features=True,results=reports)
    (root/'cached-draft-features-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--device',default='cuda:0');args=parser.parse_args();main(args.root,args.device)
