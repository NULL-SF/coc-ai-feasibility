"""One bounded worst-represented-TH draft inference batch; no battles or updates."""
import argparse,json,time
from pathlib import Path
import torch
from training.entity_set_policy import EntitySetPolicy
from training.spatial_draft import DraftBuilder


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--batch',type=int,default=256);p.add_argument('--th',type=int,default=18);args=p.parse_args()
 torch.set_num_threads(1);torch.manual_seed(15);torch.cuda.set_device('cuda:0')
 catalog=json.loads(Path('runs/free-army-all-townhalls-20261121/catalog.json').read_text())
 item=next(r for r in catalog['eligible'] if r['split']=='train' and r['entry']['townhall']==args.th)
 scenario=dict(item['scenario'],policy_input_encoding='typed-entities-v1',policy_entity_set_current=True,
               policy_entity_set_draft=True,policy_native_positions=True,policy_position_subdivisions=2)
 profile=item['profile'];t=time.monotonic()
 builders=[DraftBuilder(scenario,profile) for _ in range(args.batch)]
 observations=[builder.observation() for builder in builders]
 build=time.monotonic()-t;t=time.monotonic()
 warmed=[builder.observation() for builder in builders]
 warm_build=time.monotonic()-t
 assert all(a['typed_entities']['entities'] is b['typed_entities']['entities'] for a,b in zip(observations,warmed))
 model=EntitySetPolicy(native_positions=True,layers=2).to('cuda:0')
 torch.cuda.reset_peak_memory_stats('cuda:0');t=time.monotonic()
 outputs=model.draft.act_batch(observations,greedy=True)
 torch.cuda.synchronize('cuda:0');duration=time.monotonic()-t
 report=dict(batch=args.batch,townhall=args.th,entity_count=len(observations[0]['typed_entities']['entities']),
             candidate_count=len(observations[0]['resources']),build_seconds=build,warm_build_seconds=warm_build,inference_seconds=duration,
             peak_gib=torch.cuda.max_memory_allocated('cuda:0')/2**30,actions=len(outputs),
             scope='Identical initial draft states repeated for a memory bound; no native battles or updates; does not measure full draft time')
 assert len(outputs)==args.batch
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
