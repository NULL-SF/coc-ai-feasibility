"""End-to-end frozen CPU-physics throughput: one vs two independent GPU actors."""
import argparse,json,os,subprocess,time,statistics
from pathlib import Path
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');OUT=ROOT/'inference-replicas'
def child(a):
 import torch
 from coc_battle import HeadlessBattle
 from tools.host_bionic_service import HostBionicService
 from training.spatial_models import SharedSpatialPolicy
 from training.layout_tasks import task_from_record
 from training.process_rollout import ProcessRollouts
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 state=torch.load(ROOT/'th11-complete-multi-wait/best.pt',map_location='cpu',weights_only=False);model=SharedSpatialPolicy(recurrent=True).to(a.device).eval();model.load_state_dict(state['model']);fixed=state['config']['fixed_attack'];records=[x for x in json.loads((ROOT/'th11-complete-catalog.json').read_text())['eligible'] if x['split']=='train'];tasks=[]
 for i in range(a.shard*32,(a.shard+1)*32) if a.replicas==2 else range(64):
  r=records[i%len(records)];s,_=task_from_record(r,510000+i);s['policy_wait_ticks']=state['config']['wait_ticks'];tasks.append((s,r['entry']['id'],torch.Generator(device=a.device).manual_seed(520000+i).get_state()))
 def collect(pool,tt):
  t=time.time();fs=[pool.submit(s,fixed['profile'],fixed['plan'],version=state['version'],layout_id=i,label='replica-benchmark',inference_rng_state=rng) for s,i,rng in tt];rr=[f.result()[0] for f in fs];return dict(start=t,end=time.time(),cases=len(rr),decisions=sum(x['decisions'] for x in rr),rejected_commands=sum(x['rejected_commands'] for x in rr))
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env,ProcessRollouts(model.combat,env,workers=32//a.replicas,max_batch=32,wait_seconds=.003,packed_observations=True,packed_trajectories=True) as pool:
  collect(pool,tasks[:32//a.replicas]);(a.directory/f'ready-{a.shard}').touch()
  results=[]
  for repeat in range(3):
   while not (a.directory/f'go-{repeat}').exists():time.sleep(.02)
   row=collect(pool,tasks);assert row['rejected_commands']==0;results.append(row);(a.directory/f'done-{a.shard}-{repeat}').touch()
  (a.directory/f'worker-{a.shard}.json').write_text(json.dumps(results))
def main(a):
 OUT.mkdir(exist_ok=False);report=dict(state='running',scope='Original CPU physics; identical64TRAIN tasks and per-case action RNG, complete fixed army, same32 total CPU rollout workers; one process/GPU vs two isolated actor processes/GPUs. Startup excluded; no weight updates.',results=[])
 for replicas in (1,2):
  directory=OUT/str(replicas);directory.mkdir();processes=[]
  for shard in range(replicas):
   log=(directory/f'worker-{shard}.log').open('w');processes.append(subprocess.Popen([os.sys.executable,__file__,'--child','--device',f'cuda:{shard*2}','--shard',str(shard),'--replicas',str(replicas),'--directory',str(directory)],stdout=log,stderr=log));log.close()
  while not all((directory/f'ready-{i}').exists() for i in range(replicas)):
   if any(p.poll() is not None for p in processes):raise RuntimeError('Replica exited during startup; inspect worker log')
   time.sleep(.1)
  for repeat in range(3):
   (directory/f'go-{repeat}').touch()
   while not all((directory/f'done-{i}-{repeat}').exists() for i in range(replicas)):time.sleep(.02)
  for p in processes:
   if p.wait()!=0:raise RuntimeError('Replica failed')
  workers=[json.loads((directory/f'worker-{i}.json').read_text()) for i in range(replicas)]
  for repeat in range(3):
   rr=[w[repeat] for w in workers];dt=max(r['end'] for r in rr)-min(r['start'] for r in rr);report['results'].append(dict(replicas=replicas,repeat=repeat,seconds=dt,battles_per_minute=3840/dt,decisions=sum(r['decisions'] for r in rr),rejected_commands=sum(r['rejected_commands'] for r in rr)))
  (OUT/'report.json').write_text(json.dumps(report,indent=2))
 report['state']='complete';report['speedup']=statistics.median(r['seconds'] for r in report['results'] if r['replicas']==1)/statistics.median(r['seconds'] for r in report['results'] if r['replicas']==2);(OUT/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--child',action='store_true');p.add_argument('--device');p.add_argument('--shard',type=int,default=0);p.add_argument('--replicas',type=int,default=1);p.add_argument('--directory',type=Path);a=p.parse_args();child(a) if a.child else main(a)
