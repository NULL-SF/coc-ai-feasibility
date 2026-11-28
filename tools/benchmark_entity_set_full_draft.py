"""Bounded full 256-plan draft pressure check; no battle or optimizer update."""
import argparse,json,time,resource
from pathlib import Path
import torch
from training.entity_set_policy import EntitySetPolicy
from training.spatial_draft import sample_plans


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--batch',type=int,default=256);p.add_argument('--th',type=int,default=18);args=p.parse_args()
 torch.set_num_threads(1);torch.manual_seed(321);torch.cuda.set_device('cuda:0')
 catalog=json.loads(Path('runs/free-army-all-townhalls-20261121/catalog.json').read_text())
 item=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==args.th)
 s=dict(item['scenario'],policy_input_encoding='typed-entities-v1',policy_entity_set_current=True,policy_entity_set_draft=True,
        policy_native_positions=True,policy_position_subdivisions=2)
 model=EntitySetPolicy(native_positions=True,layers=2).to('cuda:0');torch.cuda.reset_peak_memory_stats('cuda:0')
 start=time.monotonic();result=sample_plans(model.draft,[(s,item['profile'])]*args.batch)
 torch.cuda.synchronize();elapsed=time.monotonic()-start
 lengths=[len(steps) for _,steps in result]
 report=dict(batch=args.batch,th=args.th,seconds=elapsed,mean_decisions=sum(lengths)/len(lengths),max_decisions=max(lengths),
    total_decisions=sum(lengths),peak_gpu_gib=torch.cuda.max_memory_allocated('cuda:0')/2**30,
    peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
    scope=f'{args.batch} independent untrained policy drafts on one TH{args.th} layout; no original battles or optimizer updates')
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
