"""Checkpoint-stop native workers, compare actors, restart the same saved training state."""
import json,os,signal,subprocess,sys,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 launch=json.loads((ROOT/'runs/current-unified-run.json').read_text());run=Path(launch['run']);pid=launch['pid']
 out=ROOT/'runs'/('unified-v2-live-inference-'+time.strftime('%Y%m%d-%H%M%S'));out.mkdir(exist_ok=False)
 def write(x):(out/'live-benchmark.json').write_text(json.dumps(x,indent=2)+'\n')
 before=json.loads((run/'status.json').read_text());minimum=before['completed_batches']+1
 deadline=time.monotonic()+240
 while True:
  status=json.loads((run/'status.json').read_text())
  if status['state']=='sampling' and status['completed_batches']>=minimum:break
  if time.monotonic()>deadline:raise TimeoutError('No sampling boundary reached; live run left unchanged')
  time.sleep(.1)
 record=dict(state='pausing',run=str(run),pid=pid,completed_batches=status['completed_batches'],completed_optimizer_steps=status['completed_optimizer_steps'],pause_started=time.time())
 child=None;paused=False
 try:
  os.kill(pid,signal.SIGINT);paused=True
  stop_deadline=time.monotonic()+120
  while True:
   try:state=Path(f'/proc/{pid}/stat').read_text().split()[2]
   except OSError:break
   if state in ('Z','X'):break
   if time.monotonic()>stop_deadline:raise TimeoutError('Training did not shut down cleanly')
   time.sleep(.2)
  actual=json.loads((run/'status.json').read_text())
  record.update(state='benchmarking',completed_batches=actual['completed_batches'],completed_optimizer_steps=actual['completed_optimizer_steps']);write(record)
  (run/'inference-benchmark-pause.json').write_text(json.dumps(record,indent=2)+'\n')
  shutil.copyfile(run/'latest.pt',out/'frozen-checkpoint.pt')
  cmd=[str(ROOT/'.venv/bin/python'),'-u','tools/benchmark_unified_inference.py','--checkpoint',str(out/'frozen-checkpoint.pt'),'--output',str(out/'report.json')]
  print(json.dumps(dict(event='paused_at_boundary',**record)),flush=True)
  with (out/'benchmark.log').open('w') as log:
   child=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT)),stdout=log,stderr=subprocess.STDOUT)
   rc=child.wait(timeout=1200)
  record.update(state='complete' if rc==0 else 'benchmark_failed',returncode=rc)
 finally:
  if child is not None and child.poll() is None:
   child.terminate()
   try:child.wait(timeout=20)
   except subprocess.TimeoutExpired:child.kill();child.wait()
  if paused:
   command=list(launch['command'])
   if '--resume' in command:command[command.index('--resume')+1]=str(run/'latest.pt')
   else:command+=['--resume',str(run/'latest.pt')]
   with Path(launch['log']).open('ab') as log:
    resumed=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT)),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   launch.update(pid=resumed.pid,command=command,last_resume=time.time())
   (ROOT/'runs/current-unified-run.json').write_text(json.dumps(launch,indent=2)+'\n')
   record['new_pid']=resumed.pid;record['resumed_at']=time.time();record['pause_seconds']=record['resumed_at']-record['pause_started']
   record['training_resumed']=True;write(record)
   (run/'inference-benchmark-pause.json').write_text(json.dumps(record,indent=2)+'\n')
   print(json.dumps(dict(event='training_resumed',**record)),flush=True)
 if record.get('returncode')!=0:raise RuntimeError('Benchmark failed; training resumed; inspect benchmark.log')
if __name__=='__main__':main()
