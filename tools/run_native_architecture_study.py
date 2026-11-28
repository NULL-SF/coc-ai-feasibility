"""Four GPU slots, matched architecture jobs, live metrics and frozen audits."""
import fcntl,json,os,subprocess,sys,time,traceback

class AdoptedProcess:
 def __init__(self,pid,directory,phase):self.pid=pid;self.directory=directory;self.phase=phase
 def poll(self):
  stat=Path(f"/proc/{self.pid}/stat")
  if stat.exists() and stat.read_text().split(") ",1)[1].split()[0]!="Z":return None
  target=self.directory/("summary.json" if self.phase=="train" else "frozen-"+self.phase+"/summary.json")
  return 0 if target.exists() else 1

from pathlib import Path
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
STUDY=ROOT/os.environ.get('COC_ARCH_STUDY','native-architecture-study-20261120')
def read(path,default=None):
 try:return json.loads(path.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return default

def write(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':')));tmp.replace(path)

class Metrics:
 def __init__(self,batch_battles=64):self.batch_battles=batch_battles;self.position=0;self.buffer='';self.updates=[];self.validation=[];self.greedy=[];self.initial=None;self.selected=None;self.rejected=0;self.latest_elapsed=0.;self.last_sampler={};self.time_origin=None;self.train_damage=[];self.last_group={}
 def update(self,path):
  if not path.exists():return
  with path.open() as stream:stream.seek(self.position);self.buffer+=stream.read();self.position=stream.tell()
  lines=self.buffer.split('\n');self.buffer=lines.pop()
  for line in lines:
   if not line:continue
   r=json.loads(line);kind=r['event']
   if 'timestamp' in r and 'elapsed' in r:
    if self.time_origin is None:self.time_origin=r['timestamp']-r['elapsed']
    r['elapsed']=r['timestamp']-self.time_origin
   self.latest_elapsed=r.get('elapsed',self.latest_elapsed)
   if kind=='episode':
    self.rejected+=r.get('rejected_commands',0)
    if r.get('label')=='train':self.train_damage.append(r['damage'])
   elif kind=='group_relative':self.last_group=r
   elif kind=='selected_checkpoint':self.selected=r.get('selected_version')
   elif kind=='sampler':self.last_sampler=r
   elif kind=='validation' and self.selected is None:self.validation.append(dict(update=r['version'],battles=r['version']*self.batch_battles,minutes=r['elapsed']/60,rate=r['three_star_rate'],stars=r['mean_stars'],damage=r['mean_damage'],cases=r['cases']))
   elif kind=='validation-greedy' and self.selected is None:self.greedy.append(dict(update=r['version'],battles=r['version']*self.batch_battles,minutes=r['elapsed']/60,rate=r['three_star_rate'],stars=r['mean_stars'],damage=r['mean_damage'],cases=r['cases']))
   elif kind=='update':
    c=r.get('combat',{});sample=r['collection_seconds'];opt=r['optimizer_seconds']
    self.updates.append(dict(train_damage=sum(self.train_damage)/len(self.train_damage) if self.train_damage else None,group_reward_std=self.last_group.get('mean_reward_std'),zero_variance_fraction=self.last_group.get('zero_variance_groups',0)/max(1,self.last_group.get('groups',0)),update=r['version'],battles=r['version']*self.batch_battles,minutes=r['elapsed']/60,rate=r['train_three_star_rate'],score=r['train_score'],value_loss=c.get('value_loss'),policy_loss=c.get('policy_loss'),entropy=c.get('entropy'),kl=c.get('approx_kl'),max_kl=r.get('maximum_minibatch_kl'),explained_variance=c.get('old_critic_explained_variance'),clip_fraction=c.get('clip_fraction'),gradient_norm=r.get('gradient_norm'),sampling_seconds=sample,optimizer_seconds=opt,battles_per_minute=60*self.batch_battles/(sample+opt),replay_error=r['initial_replay_max_abs_log_ratio'],optimizer_steps=r['optimizer_steps'],planned_steps=r['planned_optimizer_steps'],rejected=r['rejected_commands'],backbone_lr=r.get('learning_rates',[None,None])[0],combat_lr=r.get('learning_rates',[None,None])[-1],inference_batch=self.last_sampler.get('mean_inference_batch')))
    self.train_damage=[]

def main():
 lock=(STUDY/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);lock.write(str(os.getpid()));lock.flush()
 protocol=read(STUDY/'protocol.json');assert read(STUDY/'preflight.json',{}).get('passed'),'GPU/native preflight must pass before starting jobs'
 assert read(ROOT/'native-integer-mask-verification.json',{}).get('passed'),'Native mask audit must pass'
 from tools.isolate_coc_display import isolate_display
 display_cpus=protocol.get('runtime_cpu_isolation',{}).get('display_cpus',[])
 if display_cpus:write(STUDY/'display-affinity.json',dict(processes=isolate_display(display_cpus)))
 resume='--resume' in sys.argv
 previous=read(STUDY/'monitor.json',{}) if resume else {}
 oldstates=read(STUDY/'jobs.json',{}) if resume else {}
 if not resume:
  for arm in protocol['arms']:
   if (Path(arm['directory'])/'latest.pt').exists():raise RuntimeError('Study has existing checkpoints; use --resume to adopt running jobs')
 states={arm['name']:oldstates.get(arm['name'],dict(state='queued',phase='train',device=None,pid=None)) for arm in protocol['arms']}
 metrics={arm['name']:Metrics(protocol.get('batch_battles',64)) for arm in protocol['arms']};pending=[];active={};began=previous.get('started',time.time())
 slots=protocol.get('gpu_slots',protocol['gpus'])
 for arm in protocol['arms']:
  state=states[arm['name']]
  if state['state']=='running':
   slot=next(i for i,d in enumerate(slots) if d==state['device'] and i not in active)
   active[slot]=(arm,state['phase'],AdoptedProcess(state['pid'],Path(arm['directory']),state['phase']))
  elif state['state']=='queued':pending.append(arm)
 def launch(arm,slot,phase):
  device=slots[slot]
  directory=Path(arm['directory'])
  if phase=='train':command=[sys.executable,'-u','-m','training.layout_exploration','--config',str(directory/'config.json'),'--catalog',protocol.get('catalog',str(ROOT/'th11-complete-catalog.json')),'--output',str(directory),'--device',device]
  else:
   command=[sys.executable,'-u','-m','tools.evaluate_tactical_candidates','--output',str(directory.relative_to(ROOT)/('frozen-'+phase)),'--device',device,'--workers',str(protocol.get('cpu_workers_per_run',6)),'--catalog',protocol.get('catalog',str(ROOT/'th11-complete-catalog.json')),'--splits',*protocol.get('final_splits',['train','validation']),'--candidates',str(directory.relative_to(ROOT)/'best.pt'),'--repeats','3' if phase=='sampled' else '1']
   if phase=='greedy':command+=['--greedy']
  if phase=='train' and (directory/'latest.pt').exists():command+=['--resume']
  def child_resources():
   isolation=read(STUDY/'protocol.json',{}).get('runtime_cpu_isolation',{})
   cpus=arm.get('training_cpus',isolation.get('training_cpus'))
   if cpus:
    os.sched_setaffinity(0,set(cpus))
   os.setpriority(os.PRIO_PROCESS,0,10)
  with (directory/(phase+'.log')).open('a') as log:process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=child_resources)
  states[arm['name']].update(state='running',phase=phase,device=device,pid=process.pid,started=time.time())
  active[slot]=(arm,phase,process);print(json.dumps(dict(event='started',name=arm['name'],phase=phase,device=device,pid=process.pid)),flush=True)
 while pending or active:
  for slot,device in enumerate(slots):
   if slot not in active and pending:launch(pending.pop(0),slot,'train')
  for slot,(arm,phase,process) in list(active.items()):
   code=process.poll()
   if code is None:continue
   del active[slot]
   if code:
    states[arm['name']].update(state='failed',exit_code=code,finished=time.time());print('FAILED',arm['name'],phase,code,flush=True)
   elif phase=='train':launch(arm,slot,'sampled')
   elif phase=='sampled':launch(arm,slot,'greedy')
   else:states[arm['name']].update(state='complete',finished=time.time())
  runs=[]
  for arm in protocol['arms']:
   directory=Path(arm['directory']);m=metrics[arm['name']];m.update(directory/'metrics.jsonl');status=read(directory/'status.json',{})
   runs.append(dict(**arm,job=states[arm['name']],status=status,train=m.updates,validation=m.validation,greedy=m.greedy,rejected_commands=m.rejected,pending_train_cases=len(m.train_damage),last_elapsed_seconds=m.latest_elapsed,summary=read(directory/'summary.json'),frozen_sampled=read(directory/'frozen-sampled/summary.json'),frozen_greedy=read(directory/'frozen-greedy/summary.json')))
  snapshot=dict(state='running' if active or pending else 'complete',updated=time.time(),started=began,elapsed_seconds=time.time()-began,protocol=protocol,runs=runs)
  write(STUDY/'monitor.json',snapshot);write(STUDY/'jobs.json',states)
  if active or pending:time.sleep(5)
 write(STUDY/'summary.json',snapshot)
 print('Study complete',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  write(STUDY/'runner-failure.json',dict(traceback=traceback.format_exc(),time=time.time()));raise
