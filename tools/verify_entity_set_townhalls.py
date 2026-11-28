"""Check independent draft sampling against every represented TH profile."""
import argparse,json,time
from pathlib import Path
import torch
from coc_battle import validate_army_plan
from training.entity_set_policy import EntitySetPolicy
from training.spatial_draft import sample_plan


def main():
 p=argparse.ArgumentParser();p.add_argument('--catalog',type=Path,default=Path('runs/free-army-all-townhalls-20261121/catalog.json'))
 p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');args=p.parse_args()
 torch.set_num_threads(1);torch.manual_seed(93);model=EntitySetPolicy(native_positions=True,layers=1).to(args.device)
 catalog=json.loads(args.catalog.read_text());items={}
 for item in catalog['eligible']:items.setdefault(item['entry']['townhall'],item)
 report=[]
 for th,item in sorted(items.items()):
  s=item['scenario'].copy();s.update(policy_input_encoding='typed-entities-v1',policy_entity_set_current=True,policy_entity_set_draft=True,
     policy_native_positions=True,policy_position_subdivisions=2)
  started=time.monotonic()
  try:
   plan,steps=sample_plan(model.draft,s,item['profile']);validate_army_plan(plan,item['profile'])
   with torch.no_grad():
    errors=[abs(float(model.draft.evaluate_batch([step['observation']],[step['action']])[0][0])-step['log_prob'])
            for step in (steps[0],steps[len(steps)//2],steps[-1])]
   row=dict(th=th,passed=max(errors)<1e-4,decisions=len(steps),replay_error=max(errors),seconds=time.monotonic()-started)
  except Exception as e:
   import traceback
   row=dict(th=th,passed=False,error=repr(e),traceback=traceback.format_exc(),seconds=time.monotonic()-started)
  report.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
 args.output.parent.mkdir(parents=True,exist_ok=True)
 args.output.write_text(json.dumps(dict(rows=report,passed=all(r['passed'] for r in report)),ensure_ascii=False,indent=2)+'\n')
 if not all(r['passed'] for r in report):raise SystemExit(1)

if __name__=='__main__':main()
