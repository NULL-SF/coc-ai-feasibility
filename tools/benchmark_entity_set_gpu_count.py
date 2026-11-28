"""Compare one and four GPUs on the same real native rollout trajectories."""
import argparse,copy,json,random,time,cProfile,pstats
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.entity_set_policy import EntitySetPolicy
from training.spatial_draft import sample_plans
from training.process_rollout import ProcessRollouts
from training.group_relative import group_advantages
from training.multigpu_grpo import MultiGPUGroupLearner
from training.models import parameter_vector

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--profile-single',action='store_true');a=p.parse_args()
 torch.set_num_threads(1);torch.manual_seed(913);random.seed(913)
 saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False);cfg=saved['config'];model=EntitySetPolicy(native_positions=True,layers=cfg['entity_layers'],query_chunk=cfg['entity_query_chunk']).to('cuda:0');model.load_state_dict(saved['model'])
 data=json.loads(Path('visualization/ai-replays/hybrid240-train-7de39e42c60c2680139d1a34.json').read_text());scenario=data['scenario'];profile=data['profile'];scenario.update(policy_input_encoding='typed-entities-v1',policy_entity_set_current=True,policy_entity_set_draft=True,policy_native_positions=True,policy_position_subdivisions=2,policy_wait_ticks=cfg['wait_ticks'])
 drafted=sample_plans(model.draft,[(scenario,profile)]*8);print(json.dumps(dict(stage='drafted',count=8)),flush=True)
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True) as env:
  with ProcessRollouts(model.combat,env,workers=4,max_batch=8,packed_observations=True,packed_trajectories=True) as pool:
   futures=[pool.submit(scenario,profile,plan,version=saved['version'],layout_id='gpu-count-test',label='preflight') for plan,_ in drafted]
   results=[f.result(timeout=900) for f in futures]
 assert all(e['outcome']['ended'] and not e['rejected_commands'] for e,_ in results)
 adv,diag=group_advantages([e['score'] for e,_ in results]);entries=[dict(version=saved['version'],group_advantage=x,draft=draft,combat=combat) for ((_,draft),(e,combat),x) in zip(drafted,results,adv)]
 if diag['zero_variance']:
  for i,e in enumerate(entries):e['group_advantage']=1. if i%2 else -1.
  diag['synthetic_advantage_for_zero_variance']=True
 print(json.dumps(dict(stage='sampled',scores=[e['score'] for e,_ in results],draft=sum(len(e['draft']) for e in entries),combat=sum(len(e['combat']) for e in entries))),flush=True)
 reports=[];vectors=[]
 profiles=[]
 for devices in ([['cuda:0']] if a.profile_single else (['cuda:0'],['cuda:0','cuda:2','cuda:3','cuda:4'])):
  m=EntitySetPolicy(native_positions=True,layers=cfg['entity_layers'],query_chunk=cfg['entity_query_chunk']).to('cuda:0');m.load_state_dict(saved['model']);learner=MultiGPUGroupLearner(m,devices=devices,include_draft=True,advantage_method='grpo',epochs=3,minibatch_episodes=64,entropy=cfg['entropy'],learning_rate=cfg['lr'],backbone_learning_rate=cfg['lr']/3,target_kl=None,adaptive_kl=False);learner.optimizer.load_state_dict(copy.deepcopy(saved['optimizer']));learner.version=saved['version'];learner.numeric_replay=True
  if a.profile_single:
   old_shard=learner._shard
   def profiled(*args):
    profiler=cProfile.Profile();result=profiler.runcall(old_shard,*args);profiles.append(profiler);return result
   learner._shard=profiled
  random.seed(77);t=time.perf_counter();r=learner.update(entries*8);elapsed=time.perf_counter()-t;vectors.append(parameter_vector(m));reports.append(dict(devices=devices,seconds=elapsed,episodes=64,unique_real_episodes=8,optimizer_steps=r['optimizer_steps'],input_preparation_seconds=r['input_preparation_seconds'],replay_error=r['initial_replay_max_abs_log_ratio'],parameter_deltas=r['parameter_deltas']));print(json.dumps(reports[-1]),flush=True)
 diff=(vectors[0]-vectors[1]).abs() if len(vectors)>1 else None
 profile=[]
 if profiles:
  stats=pstats.Stats(*profiles)
  for (filename,line,name),(calls0,calls,total,cumulative,_) in sorted(stats.stats.items(),key=lambda x:x[1][3],reverse=True)[:35]:
   profile.append(dict(function=f'{filename}:{line}:{name}',calls=calls,self_seconds=total,cumulative_seconds=cumulative))
 report=dict(checkpoint_version=saved['version'],sampling='8 actual independently drafted original-engine episodes on one layout, repeated 8 times to simulate 64-episode update',training_epochs=3,group_diagnostic=diag,results=reports,parameter_max_abs_difference=diff.max().item() if diff is not None else None,parameter_mean_abs_difference=diff.mean().item() if diff is not None else None,profile=profile,scope='Short same-data engineering comparison during concurrent live workload; no experimental weights modified; cProfile timings overlap and include CUDA synchronizations')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
