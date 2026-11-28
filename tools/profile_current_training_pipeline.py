"""Measure current64-battle on-policy training stages after worker IPC packing."""
import argparse,json,time,statistics
from pathlib import Path
import psutil,torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.spatial_models import SharedSpatialPolicy
from training.shared_learner import SharedPPOLearner
from training.layout_tasks import task_from_record
from training.process_rollout import ProcessRollouts
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');OUT=ROOT/'current-pipeline-profile'
def main():
 global OUT
 parser=argparse.ArgumentParser();parser.add_argument('--output',default='current-pipeline-profile');parser.add_argument('--checkpoint',default='th11-complete-multi-wait/best.pt');parser.add_argument('--subdivisions',type=int,default=1,choices=[1,2]);parser.add_argument('--skip-profiler',action='store_true');args=parser.parse_args();OUT=ROOT/args.output
 OUT.mkdir(exist_ok=False);torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 state=torch.load(ROOT/args.checkpoint,map_location='cpu',weights_only=False);m=SharedSpatialPolicy(recurrent=True).to('cuda:0');m.load_state_dict(state['model']);learner=SharedPPOLearner(m,epochs=3,minibatch_episodes=16,gae_lambda=.999,target_kl=.025,adaptive_kl=True);learner.numeric_replay=True;learner.vectorized_recurrent=True;learner.version=state['version'];fixed=state['config']['fixed_attack'];records=[r for r in json.loads((ROOT/'th11-complete-catalog.json').read_text())['eligible'] if r['split']=='train'];cursor=0
 def cpu():
  current=psutil.Process();result={}
  for p in [current]+current.children(recursive=True):
   try:t=p.cpu_times();result[p.pid]=t.user+t.system
   except psutil.Error:pass
  return result
 def delta(before,after):return sum(v-before.get(pid,v) for pid,v in after.items())
 report=dict(state='running',scope='Original CPU physics, complete fixed army, current worker-packed numerical trajectories.64 sampled battles/update,16 episodes/minibatch,3PPO epochs. Two real on-policy updates for timing, plus16-case profiler. Weights are diagnostic and discarded. GPU0;32 CPU workers; startup excluded.',cycles=[])
 def save():
  p=OUT/'report.tmp';p.write_text(json.dumps(report,indent=2));p.replace(OUT/'report.json')
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env,ProcessRollouts(m.combat,env,workers=32,max_batch=32,wait_seconds=.003,packed_observations=True,packed_trajectories=True) as pool:
  def collect(count):
   nonlocal cursor
   m.eval();before=pool.stats();cpu_before=cpu();t=time.monotonic();jobs=[]
   for _ in range(count):
    item=records[cursor%len(records)];s,_=task_from_record(item,1010000+cursor);cursor+=1;s['policy_wait_ticks']=state['config']['wait_ticks'];s['policy_position_subdivisions']=args.subdivisions;jobs.append(pool.submit(s,fixed['profile'],fixed['plan'],version=learner.version,layout_id=item['entry']['id'],label='pipeline-profile'))
   rr=[f.result() for f in jobs];seconds=time.monotonic()-t;cpu_after=cpu();after=pool.stats();assert all(e['rejected_commands']==0 for e,_ in rr)
   data=[dict(version=learner.version,combat=steps) for e,steps in rr];names={k for e,_ in rr for k in e['timings']}
   return data,dict(seconds=seconds,cpu_core_seconds=delta(cpu_before,cpu_after),main_cpu_seconds=cpu_after[psutil.Process().pid]-cpu_before[psutil.Process().pid],battles_per_minute=60*count/seconds,decisions=sum(len(steps) for e,steps in rr),inference_seconds=after['inference_seconds']-before['inference_seconds'],mean_inference_batch=(after['inference_requests']-before['inference_requests'])/max(1,after['inference_batches']-before['inference_batches']),mean_episode_seconds={k:statistics.mean(e['timings'].get(k,0.) for e,_ in rr) for k in names})
  collect(32)
  for cycle in range(2):
   data,sampling=collect(64);m.train();before=cpu();torch.cuda.reset_peak_memory_stats();t=time.monotonic();stats=learner.update(data);seconds=time.monotonic()-t;after=cpu();row=dict(cycle=cycle,sampling=sampling,optimizer_seconds=seconds,optimizer_cpu_seconds=delta(before,after),gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),optimizer_steps=stats['optimizer_steps'],replay_error=stats['initial_replay_max_abs_log_ratio'],training_battles_per_minute=3840/(sampling['seconds']+seconds));report['cycles'].append(row);save();print(json.dumps(row),flush=True)
  if args.skip_profiler:
   report['state']='complete';save();print(json.dumps(report),flush=True);return
  data,_=collect(16);m.train()
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
   t=time.monotonic();learner.update(data);torch.cuda.synchronize();wall=time.monotonic()-t
  events=prof.events();report['optimizer_profile']=dict(cases=16,wall_seconds=wall,cuda_event_duration_sum_seconds=sum(e.device_time_total for e in events if e.device_type==torch.autograd.DeviceType.CUDA)/1e6,top_self_cpu=[dict(name=e.key,calls=e.count,seconds=e.self_cpu_time_total/1e6) for e in sorted(prof.key_averages(),key=lambda x:x.self_cpu_time_total,reverse=True)[:15]])
 report['state']='complete';save();print(json.dumps(report),flush=True)
if __name__=='__main__':main()
