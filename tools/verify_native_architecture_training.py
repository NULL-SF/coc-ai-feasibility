"""Real original CPU battles plus a GPU PPO update for every study architecture."""
import json,time,gc
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.spatial_models import SharedSpatialPolicy
from training.shared_learner import SharedPPOLearner
from training.layout_tasks import task_from_record
from training.process_rollout import ProcessRollouts
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');STUDY=ROOT/'native-architecture-study-20261120'
def main():
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 protocol=json.loads((STUDY/'protocol.json').read_text());records=[r for r in json.loads((ROOT/'th11-complete-catalog.json').read_text())['eligible'] if r['split']=='train'];start=time.monotonic();rows=[]
 model=SharedSpatialPolicy(native_positions=True).to('cuda:2')
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env,ProcessRollouts(model.combat,env,workers=6,max_batch=8,wait_seconds=.003,packed_observations=True,packed_trajectories=True) as pool:
  for arm in protocol['arms']:
   torch.manual_seed(17);cfg=json.loads((Path(arm['directory'])/'config.json').read_text());model=SharedSpatialPolicy(architecture=cfg['architecture'],map_channels=cfg['map_channels'],residual_blocks=cfg['residual_blocks'],native_positions=True).to('cuda:2').eval();pool.model=model.combat
   learner=SharedPPOLearner(model,epochs=1,minibatch_episodes=8,gae_lambda=.999,target_kl=.025);learner.numeric_replay=True;learner.vectorized_recurrent=True
   jobs=[];t=time.monotonic()
   for i,item in enumerate(records[:16]):
    s,_=task_from_record(item,1500000+i);s.update(policy_position_subdivisions=2,policy_native_positions=True,policy_wait_ticks=cfg['wait_ticks'])
    jobs.append(pool.submit(s,cfg['fixed_attack']['profile'],cfg['fixed_attack']['plan'],version=0,layout_id=item['entry']['id'],label='native-architecture-preflight',greedy=i==15))
   results=[f.result() for f in jobs];assert all(e['rejected_commands']==0 for e,_ in results)
   sampled=[step for e,steps in results for step in steps if 'cell' in step['action']]
   assert sampled and all(0<=s['action']['offset_x']<256 and 0<=s['action']['offset_y']<256 for s in sampled)
   before=model.combat.position_offsets.x_head.weight.detach().clone();torch.cuda.reset_peak_memory_stats("cuda:2");model.train();stats=learner.update([dict(version=0,combat=steps) for e,steps in results]);delta=float((model.combat.position_offsets.x_head.weight.detach()-before).norm())
   assert stats['initial_replay_max_abs_log_ratio']<.001,stats
   assert delta>0 and stats['optimizer_steps']>0
   row=dict(name=arm['name'],battles=16,greedy_battles=1,rejected_commands=0,spatial_decisions=len(sampled),offset_gradient_parameter_delta=delta,replay_error=stats['initial_replay_max_abs_log_ratio'],optimizer_steps=stats['optimizer_steps'],gpu_peak_bytes=torch.cuda.max_memory_allocated("cuda:2"),device=str(model.device),seconds=time.monotonic()-t)
   rows.append(row);(STUDY/'preflight-progress.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
   del learner;gc.collect()
 report=dict(passed=True,reports=rows,total_battles=sum(r['battles'] for r in rows),scope='Fresh random policies;full native integer actions;original CPU physics;one real GPU PPO update per architecture. Diagnostic weights discarded;not a quality ranking.',seconds=time.monotonic()-start)
 (STUDY/'preflight.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
