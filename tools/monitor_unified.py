"""Publish live unified training metrics without touching training or checkpoints."""
import gzip,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p,default=None):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return default

def sync_public_link(run, root=ROOT):
 link=root/'visualization/unified-training-data'
 if link.exists() and not link.is_symlink():raise ValueError('Monitor data path is not a managed symlink')
 if link.is_symlink() and link.resolve()==run.resolve():return
 pending=link.with_name('.unified-training-data-'+str(os.getpid())+'.tmp')
 pending.unlink(missing_ok=True)
 pending.symlink_to(os.path.relpath(run.resolve(),link.parent))
 pending.replace(link)


def main():
 active=None;offset=0;partial='';updates=[];evaluations={};phases={};last_phase=None;published=0
 while True:
  try:
   launch=read(ROOT/'runs/current-unified-run.json',{})
   if not launch.get('run'):
    time.sleep(1);continue
   run=Path(launch['run'])
   if not (run/'manifest.json').is_file():
    time.sleep(1);continue
   if run!=active:
    active=run;offset=0;partial='';updates=[];evaluations={};phases={};last_phase=None
    events=run/'monitor-phases.jsonl'
    if events.exists():
     for line in events.read_text().splitlines():
      e=json.loads(line);phases[(e['state'],e['completed_batches'])]=e['updated_at']
   manifest=read(run/'manifest.json',{});status=read(run/'status.json',{});args=manifest.get('arguments',{})
   signature=(status.get('state'),status.get('updated_at'))
   if signature!=last_phase and status.get('updated_at'):
    last_phase=signature;event={k:status.get(k) for k in ('state','completed_batches','updated_at')}
    phases[(event['state'],event['completed_batches'])]=event['updated_at']
    with (run/'monitor-phases.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
   if time.monotonic()-published<5:time.sleep(.2);continue
   published=time.monotonic()
   metrics=run/'metrics.jsonl'
   if metrics.exists():
    with metrics.open() as f:f.seek(offset);chunk=f.read();offset=f.tell()
    lines=(partial+chunk).split('\n');partial=lines.pop()
    for line in lines:
     if not line.strip():continue
     row=json.loads(line);version=row['version'];episode_file=run/f'episodes-{version-1}.json.gz'
     with gzip.open(episode_file,'rt') as stream:episodes=json.load(stream)
     stars=[sum(e['stars']==n for e in episodes) for n in range(4)];count=len(episodes)
     row.update(train_mean_stars=row['mean_stars'],train_damage=sum(e['damage'] for e in episodes)/count,
                train_star_rates=[n/count for n in stars],train_three_star_rate=stars[3]/count,train_score=row['mean_score'],
                optimizer_step=row['total_optimizer_steps'],train_battles=version*args['groups']*args['group_size'],
                elapsed=max(0,episode_file.stat().st_mtime-launch['started_at']+row['seconds']),
                unique_plans=len({json.dumps(e['plan'],sort_keys=True) for e in episodes}),rejected_commands=sum(e['rejected_commands'] for e in episodes))
     previous=updates[-1].get('sampling',{}) if updates else {}
     sample=row.get('sampling',{})
     if sample.get('inference_requests',0)<previous.get('inference_requests',0):previous={}
     delta=lambda k:sample.get(k,0)-previous.get(k,0)
     infer=delta('inference_seconds');requests=delta('inference_requests');batches=delta('inference_batches')
     start=phases.get(('sampling',version-1));end=phases.get(('updating',version-1))
     collection=end-start if start is not None and end is not None else None
     estimated=max((e['wall_seconds'] for e in episodes),default=0)
     pause=read(run/'inference-benchmark-pause.json',{})
     affected=bool(pause.get('pause_started')) and (start is None or start<=pause['pause_started']) and pause.get('completed_batches')==version-1
     if affected:collection=None;estimated=0;infer=0
     row['benchmark_pause_affected']=affected
     row.update(collection_seconds=collection,estimated_collection_seconds=estimated,
       collection_bpm=60*count/collection if collection and collection>0 else None,
       estimated_collection_bpm=60*count/estimated if estimated>0 else None,
       optimizer_step_seconds=row['seconds']/row['optimizer_steps'] if row['optimizer_steps'] else None,
       inference_batch_seconds=None if affected else infer,inference_service_batch_ms=1000*infer/batches if batches and not affected else None,
       inference_action_amortized_ms=1000*infer/requests if requests and not affected else None,
       inference_actions_per_second=requests/infer if infer>0 else None,
       inference_batch_size=requests/batches if batches else None,
       battle_decisions=sum(len(e['journal']) for e in episodes),simulated_ticks=sum(j['ticks'] for e in episodes for j in e['journal']))
     updates.append(row)
   for p in run.glob('evaluation-*.json'):
    token=p.stem.removeprefix('evaluation-')
    if not token.isdigit() or token in evaluations:continue
    rows=read(p)
    if not isinstance(rows,list) or not rows:continue
    n=len(rows);v=int(token);star=[sum(e['stars']==k for e in rows) for k in range(4)]
    evaluations[token]=dict(version=v,optimizer_step=next((u['total_optimizer_steps'] for u in updates if u['version']==v),0),
       elapsed=max(0,p.stat().st_mtime-launch['started_at']),train_battles=v*args['groups']*args['group_size'],cases=n,
       mean_stars=sum(r['stars'] for r in rows)/n,mean_damage=sum(r['damage'] for r in rows)/n,three_star_rate=star[3]/n,star_rates=[x/n for x in star])
   pid=launch.get('pid');alive=False
   if pid:
    try:alive=Path(f'/proc/{pid}/stat').read_text().split()[2] not in ('Z','X')
    except OSError:pass
   pause=read(run/'inference-benchmark-pause.json',{})
   display_status=dict(status,state='inference_benchmark') if pause.get('state')=='benchmarking' and not pause.get('resumed_at') else status
   value=dict(updated_at=time.time(),run=str(run),pid=pid,alive=alive,status=display_status,config=args,manifest=manifest,
              updates=updates,validations=sorted(evaluations.values(),key=lambda r:r['version']),failure=read(run/'failure.json'),
              best=read(run/'evaluation-latest.json'),scope='APK18.647.5 permanent TH1–18')
   temp=run/'monitor.json.tmp';temp.write_text(json.dumps(value,ensure_ascii=False));temp.replace(run/'monitor.json')
   sync_public_link(run)
  except Exception as e:print(type(e).__name__,str(e),flush=True)
  time.sleep(.2)
if __name__=='__main__':main()
