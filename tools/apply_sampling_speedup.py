"""Apply measured sampler settings, preserving exact saved PPO state on resume."""
import json,os,signal,subprocess,sys,time,shutil,argparse
from pathlib import Path
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');OUT=ROOT/'sampling-speed'
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--report-dir',default='sampling-speed');parser.add_argument('--baseline-workers',type=int,default=6);args=parser.parse_args();OUT=ROOT/args.report_dir
 report=json.loads((OUT/'report.json').read_text());assert report['state']=='complete';best=report['selected'];base=next(x for x in report['results'] if x['workers']==args.baseline_workers and x['wait_seconds']==.003)
 if best['battles_per_minute']<base['battles_per_minute']*1.1:
  print('No >=10% gain; keep baseline');return
 runtime=ROOT/'runtime-settings.json';shutil.copyfile(runtime,OUT/'runtime-settings.before.json');settings=json.loads(runtime.read_text());settings.update(rollout_workers=best['workers'],inference_wait_seconds=best['wait_seconds'],inference_max_batch=32,sampling_revision='fixed-complete-army-measured-concurrency-20261120');tmp=runtime.with_suffix('.tmp');tmp.write_text(json.dumps(settings,indent=2));tmp.replace(runtime)
 audit=dict(started=time.time(),selected=best,baseline=base,resumed=[]);(OUT/'deployment.json').write_text(json.dumps(audit,indent=2))
 for name in ['th11-complete-short-wait','th11-complete-multi-wait']:
  run=ROOT/name
  if (run/'summary.json').exists():continue
  launch=json.loads((run/'launch.json').read_text());pid=launch['pid'];cmdline=Path(f'/proc/{pid}/cmdline')
  if not cmdline.exists() or name not in cmdline.read_bytes().decode():raise RuntimeError('Owner PID changed')
  if (run/'summary.json').exists():continue
  before=json.loads((run/'status.json').read_text());os.kill(pid,signal.SIGINT)
  deadline=time.monotonic()+100
  while Path(f'/proc/{pid}/stat').exists() and Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z':
   if time.monotonic()>deadline:raise RuntimeError('Graceful shutdown timed out; do not duplicate training')
   time.sleep(.5)
  state=__import__('torch').load(run/'latest.pt',map_location='cpu',weights_only=False)
  for f in ['failure.json','status.json','launch.json']:
   if (run/f).exists():shutil.copyfile(run/f,OUT/(name+'-before-'+f))
  if (run/'failure.json').exists():(run/'failure.json').unlink()
  command=launch['command']
  if '--resume' not in command:command.append('--resume')
  p=subprocess.Popen(command,stdout=open(ROOT/(name+'.log'),'a'),stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONPATH='.'),start_new_session=True)
  launch.update(pid=p.pid,command=command,resumed_for_sampling_speedup=time.time());(run/'launch.json').write_text(json.dumps(launch,indent=2))
  row=dict(run=name,old_pid=pid,new_pid=p.pid,pre_stop_status=before,resume_version=state['version'],saved_battles=state['battles'],note='Resume same model, optimizer, RNG, config; unfinished batch sampling may be repeated. Interrupted status archived.');audit['resumed'].append(row);(OUT/'deployment.json').write_text(json.dumps(audit,indent=2));print(json.dumps(row),flush=True)
 audit['completed']=time.time();(OUT/'deployment.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':main()
