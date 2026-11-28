"""Model-sampled original battle smoke across representative town halls."""
import argparse,json,time,traceback
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.entity_set_policy import EntitySetPolicy
from training.spatial_draft import sample_plan
from training.process_rollout import ProcessRollouts


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');args=p.parse_args()
 torch.set_num_threads(1);torch.manual_seed(711)
 model=EntitySetPolicy(native_positions=True,layers=2).to(args.device)
 catalog=json.loads(Path('runs/free-army-all-townhalls-20261121/catalog.json').read_text());report=[]
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True) as env:
  with ProcessRollouts(model.combat,env,workers=1,max_batch=8,packed_observations=True) as pool:
   for th in (1,9,11,14,18):
    item=next(i for i in catalog['eligible'] if i['split']=='train' and i['entry']['townhall']==th)
    scenario=item['scenario'].copy();profile=item['profile']
    scenario.update(policy_input_encoding='typed-entities-v1',policy_entity_set_current=True,
        policy_entity_set_draft=True,policy_native_positions=True,policy_position_subdivisions=2,policy_wait_ticks=[8,240,2048])
    started=time.monotonic()
    try:
     plan,draft=sample_plan(model.draft,scenario,profile)
     e,combat=pool.submit(scenario,profile,plan,version=0,layout_id=item['entry']['id'],label='preflight').result(timeout=600)
     errors=[]
     with torch.no_grad():
      for head,steps in ((model.draft,draft),(model.combat,combat)):
       for step in (steps[0],steps[-1]):errors.append(abs(float(head.evaluate_batch([step['observation']],[step['action']])[0][0])-step['log_prob']))
     row=dict(th=th,passed=e['outcome']['ended'] and not e['rejected_commands'] and max(errors)<1e-4,
              stars=e['stars'],damage=e['damage'],rejected=e['rejected_commands'],draft_decisions=len(draft),
              combat_decisions=len(combat),replay_error=max(errors),seconds=time.monotonic()-started,layout_id=item['entry']['id'])
    except Exception as exc:row=dict(th=th,passed=False,error=repr(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-started)
    report.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
 result=dict(rows=report,passed=all(r['passed'] for r in report),scope='One untrained model-sampled complete battle per represented TH; not a performance or accuracy evaluation')
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
