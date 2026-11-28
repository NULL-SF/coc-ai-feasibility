"""Evaluate final reward-study policies on the complete unchanged validation split."""
import argparse,json,random,time,os
from pathlib import Path
import torch
from contextlib import ExitStack
from training.spatial_models import SharedSpatialPolicy
from training.spatial_draft import sample_plan
from training.layout_tasks import task_from_record
from training.process_rollout import ProcessRollouts
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--device',required=True);a=p.parse_args();torch.set_num_threads(1)
 state=torch.load(a.directory/'latest.pt',map_location='cpu',weights_only=False);config=state['config'];model=SharedSpatialPolicy(recurrent=True).to(a.device);model.load_state_dict(state['model'])
 catalog=json.loads(Path('runs/layout-exploration-20261116/catalog.json').read_text());cases=[r for r in catalog['eligible'] if r['split']=='validation'];began=time.time();rows=[]
 with ExitStack() as stack:
  service=stack.enter_context(HostBionicService());env=stack.enter_context(HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True));pool=stack.enter_context(ProcessRollouts(model.combat,env,workers=6,packed_observations=True,max_batch=32,wait_seconds=.002));planned=[]
  for i,item in enumerate(cases):
   seed=71000+i;torch.manual_seed(seed);random.seed(seed);scenario,profile=task_from_record(item,seed);plan,_=sample_plan(model.draft,scenario,profile);planned.append((item,scenario,profile,plan,torch.cuda.get_rng_state(a.device)))
  futures=[pool.submit(s,p,plan,version=state['version'],layout_id=item['entry']['id'],label='validation',inference_rng_state=rng,reward_mode=config['reward_mode']) for item,s,p,plan,rng in planned]
  for (item,*_),future in zip(planned,futures):
   e,_=future.result();rows.append({k:e[k] for k in ['layout_id','score','stars','damage','remaining','ticks','rejected_commands','reward_sum_error','nonzero_rewards']});rows[-1]['layout_details']=item['entry'];print(json.dumps(rows[-1]),flush=True)
 result=dict(checkpoint='latest.pt',version=state['version'],cases=len(rows),mean_stars=sum(r['stars'] for r in rows)/len(rows),mean_damage=sum(r['damage'] for r in rows)/len(rows),three_star_rate=sum(r['stars']==3 for r in rows)/len(rows),mean_score=sum(r['score'] for r in rows)/len(rows),results=rows,wall_seconds=time.time()-began)
 (a.directory/'latest-full-validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print('COMPLETE',json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True)
if __name__=='__main__':main()
