"""Evaluate a saved shared policy on the fixed validation/test protocol."""
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from coc_battle.compute import resolve_model_device
from training.spatial_models import SharedSpatialPolicy
from training.shared_run import task
from training.spatial_draft import sample_plan
from training.curriculum import army_from_choice
from training.shared_rollout import episode
from training.run import write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split',choices=('validation','test'),default='test');p.add_argument('--count',type=int,default=32)
    p.add_argument('--fixed-composition',action='store_true');p.add_argument('--greedy',action='store_true');p.add_argument('--device',default='auto');a=p.parse_args()
    a.device=resolve_model_device(a.device)
    torch.set_num_threads(1);state=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    m=SharedSpatialPolicy().to(a.device);m.load_state_dict(state['model']);a.output.mkdir(parents=True,exist_ok=True);rows=[]
    with HeadlessBattle(policy_observer=True,reuse_runtime=True,max_resident_episodes=128) as env:
        for i in range(a.count):
            torch.manual_seed((70000 if a.split=='validation' else 90000)+i)
            s,profile=task(i,split=a.split,budget=state['config']['budget'])
            plan=army_from_choice(i%7,profile) if a.fixed_composition else sample_plan(m.draft,s,profile,greedy=a.greedy)[0]
            e=episode(env,s,profile,plan,m.combat,version=state['version'],directory=a.output/'episodes',greedy=a.greedy,label='checkpoint-evaluation')
            row=dict(index=i,damage=e['damage'],plan=plan,active_wait=e['active_wait_decisions'],episode_id=e['episode_id'])
            rows.append(row);print(json.dumps(row),flush=True)
    result=dict(checkpoint=str(a.checkpoint),version=state['version'],split=a.split,fixed_composition=a.fixed_composition,mode='greedy' if a.greedy else 'sampled',
        mean_damage=sum(r['damage'] for r in rows)/len(rows),full_destruction_rate=sum(r['damage']==100 for r in rows)/len(rows),episodes=rows)
    write_json(a.output/'evaluation.json',result);print(json.dumps({k:v for k,v in result.items() if k!='episodes'}),flush=True)
if __name__=='__main__':main()
