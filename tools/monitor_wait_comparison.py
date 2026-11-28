"""Incremental, source-backed monitoring for the fixed-army WAIT comparison."""
import argparse
from collections import defaultdict, deque
import gzip
import json
import math
from pathlib import Path
import time
import zlib

ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
ARMS={'th11-complete-short-wait':'单档 WAIT_8','th11-complete-multi-wait':'九档 WAIT_8…2048'}
TICKS=(8,16,32,64,128,256,512,1024,2048)


def journal_lines(path):
    """Compatibility reader for offline audit scripts; tolerate an open member."""
    try:
        with gzip.open(path,'rt') as stream:
            while True:
                line=stream.readline()
                if not line:break
                yield line
    except (EOFError,FileNotFoundError):pass


def read_json(path,default=None):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default


def read_events(path):
    try:lines=path.read_text().splitlines()
    except FileNotFoundError:return []
    result=[]
    for line in lines:
        try:result.append(json.loads(line))
        except json.JSONDecodeError:pass
    return result


def finite(value):
    return float(value) if isinstance(value,(float,int)) and math.isfinite(value) else None


def mean(values):
    values=[x for x in values if x is not None]
    return sum(values)/len(values) if values else None


def episode_summary(e,single_wait=False):
    hist={str(t):0 for t in TICKS};wait_seconds=0.;last_command=None
    for j in e.get('journal',[]):
        if j.get('forced'):continue
        t=j.get('selected_wait_ticks')
        if t is None and single_wait and j.get('action',{}).get('resource')==0:t=8
        if t is not None:
            hist[str(t)]=hist.get(str(t),0)+1
            wait_seconds+=j.get('ticks',0)*.016
        if any(c.get('result')==0 for c in j.get('commands',[])):
            last_command=max(last_command or 0,j.get('step',0)*.016)
    return dict(wait_hist=hist,wait_seconds=wait_seconds,last_command_seconds=last_command,
                action_counts=e.get('action_counts',{}),decisions=e.get('decisions',0),
                timings=e.get('timings',{}))


class JournalCache:
    """Read appended gzip bytes once, including concatenated members on resume."""
    def __init__(self,single_wait=False,max_batch=128):
        self.single_wait=single_wait;self.max_batch=max_batch;self.inode=None;self.offset=0;self.decoder=zlib.decompressobj(31)
        self.pending=b'';self.train=defaultdict(lambda:deque(maxlen=self.max_batch));self.hist=defaultdict(int)
        self.episodes=0;self.errors=0
    def update(self,path):
        try:stat=path.stat()
        except FileNotFoundError:return
        if self.inode not in (None,stat.st_ino) or stat.st_size<self.offset:self.__init__(self.single_wait,self.max_batch)
        self.inode=stat.st_ino
        with path.open('rb') as stream:
            stream.seek(self.offset)
            while True:
                block=stream.read(262144)
                if not block:break
                self.offset+=len(block)
                while block:
                    if self.decoder.eof:self.decoder=zlib.decompressobj(31)
                    decoded=self.decoder.decompress(block);block=self.decoder.unused_data
                    self.pending+=decoded
                    lines=self.pending.split(b'\n');self.pending=lines.pop()
                    for line in lines:
                        try:e=json.loads(line)
                        except (json.JSONDecodeError,UnicodeDecodeError):self.errors+=1;continue
                        self.episodes+=1;small=episode_summary(e,self.single_wait)
                        for t,n in small['wait_hist'].items():self.hist[t]+=n
                        if e.get('label')=='train':self.train[e['version']].append(small)
                    if not self.decoder.eof:break


CACHES={}
LAST_DATA=None
LAST_SIGNATURE=None
LAST_PNG=0.
LAST_PNG_SIGNATURE=None


def summarize_run(run,cache):
    events=read_events(run/'metrics.jsonl');config=read_json(run/'config.json',{})
    status=read_json(run/'status.json',{});summary=read_json(run/'summary.json')
    manifests=read_events(run/'manifest-history.jsonl')
    began=min([x['timestamp'] for x in manifests if x.get('timestamp')]+[e['timestamp'] for e in events if e.get('timestamp')] or [time.time()])
    cache.update(run/'episodes.jsonl.gz')
    groups=defaultdict(list)
    for e in events:
        if e.get('event')=='episode' and e.get('label')=='train':groups[(e['version'],e.get('process_id'))].append(e)
    # A resumed update can have an earlier uncommitted record. The latest
    # occurrence owns that version; its matching process owns the sampled batch.
    updates={e['version']:e for e in events if e.get('event') in ('update','critic_calibration')}
    train=[];ppo=[];speed=[];waiting=[];transitions=[];count=0;previous_workers=None;count_at={0:0}
    coverage=[]
    for version,u in sorted(updates.items()):
        n=u.get('episodes',config.get('batch_battles',128))
        episodes=groups.get((version-1,u.get('process_id')),[])[-n:]
        count+=n;count_at[version]=count
        coordinates=dict(version=version,train_battles=count,wall_minutes=(u['timestamp']-began)/60,timestamp=u['timestamp'])
        if u['event']=='critic_calibration':continue
        stars=[e['stars'] for e in episodes];three=[e for e in episodes if e['stars']==3]
        train.append(dict(**coordinates,cases=len(episodes),expected_cases=n,
            three_star_rate=mean([int(s==3) for s in stars]),mean_stars=mean(stars),
            mean_damage=mean([e['damage'] for e in episodes]),mean_score=mean([e['score'] for e in episodes]),
            three_star_remaining=mean([e['remaining'] for e in three]),three_star_cases=len(three),
            star_counts=[stars.count(i) for i in range(4)],mean_decisions=mean([e['decisions'] for e in episodes])))
        coverage.append(len(episodes)==n)
        c=u.get('combat',{})
        ppo.append(dict(**coordinates,policy_loss=finite(c.get('policy_loss')),value_loss=finite(c.get('value_loss')),
            entropy=finite(c.get('entropy')),approx_kl=finite(c.get('approx_kl')),
            maximum_minibatch_kl=finite(u.get('maximum_minibatch_kl')),kl_stop=int(bool(u.get('kl_early_stop'))),
            clip_fraction=finite(c.get('clip_fraction')),explained_variance=finite(c.get('old_critic_explained_variance')),
            gradient_norm=finite(u.get('gradient_norm')),backbone_lr=finite((u.get('learning_rates') or [None])[0]),
            combat_lr=finite((u.get('learning_rates') or [None,None])[-1]),
            optimizer_fraction=u.get('optimizer_steps',0)/max(1,u.get('planned_optimizer_steps',1)),
            kl_early_stop=bool(u.get('kl_early_stop')),replay_log_ratio_error=finite(u.get('initial_replay_max_abs_log_ratio')),
            rejected_commands=u.get('rejected_commands',0)))
        sampler=next((e for e in reversed(events) if e.get('event')=='sampler' and e.get('version')==version-1 and e.get('process_id')==u.get('process_id') and e.get('timestamp',0)<=u['timestamp']),{})
        workers=u.get('rollout_workers');collection=u.get('collection_seconds',0);optimization=u.get('optimizer_seconds',0)
        speed.append(dict(**coordinates,workers=workers,collection_seconds=collection,optimizer_seconds=optimization,
            batch_seconds=collection+optimization,sampling_bpm=u.get('battles_per_minute'),
            training_bpm=60*n/(collection+optimization) if collection+optimization else None,
            mean_inference_batch=sampler.get('mean_inference_batch'),inference_seconds=sampler.get('inference_seconds'),
            mean_decisions=train[-1]['mean_decisions']))
        if workers!=previous_workers:
            transitions.append(dict(**coordinates,workers=workers,previous_workers=previous_workers));previous_workers=workers
        details=list(cache.train.get(version-1,[]))[-n:]
        hist={str(t):sum(e['wait_hist'].get(str(t),0) for e in details) for t in TICKS};total_wait=sum(hist.values())
        decisions=sum(e['decisions'] for e in details);actions=defaultdict(int)
        for e in details:
            for k,v in e['action_counts'].items():actions[k]+=v
        timing_keys=sorted({k for e in details for k in e['timings']})
        waiting.append(dict(**coordinates,cases=len(details),wait_hist=hist,
            wait_share=total_wait/decisions if decisions else None,
            mean_wait_duration_seconds=sum(int(t)*.016*v for t,v in hist.items())/total_wait if total_wait else None,
            policy_wait_seconds_per_battle=mean([e['wait_seconds'] for e in details]),
            last_command_seconds=mean([e['last_command_seconds'] for e in details]),
            action_counts=dict(actions),timing_seconds_per_battle={k:mean([e['timings'].get(k,0) for e in details]) for k in timing_keys}))
    validation=[];rechecks=[];high=-1
    for e in events:
        if e.get('event')!='validation':continue
        point=dict(version=e['version'],timestamp=e['timestamp'],wall_minutes=(e['timestamp']-began)/60,
            train_battles=count_at.get(e['version'],0),cases=e['cases'],three_star_rate=e['three_star_rate'],
            mean_stars=e['mean_stars'],mean_damage=e['mean_damage'],mean_score=e['mean_score'])
        if e['version']<=high:rechecks.append(point);continue
        validation.append(point);high=e['version']
    # Per-layout files may be overwritten by the final selected-checkpoint
    # recheck. Include only files whose aggregates match the plotted evaluation.
    heatmap=[]
    for v in validation:
        data=read_json(run/f"validation-{v['version']:04d}.json",{})
        result=data.get('results',[])
        if len(result)!=v['cases']:continue
        if abs(sum(e['stars'] for e in result)/len(result)-v['mean_stars'])>1e-7:continue
        if abs(sum(e['stars']==3 for e in result)/len(result)-v['three_star_rate'])>1e-9 or abs(sum(e['damage'] for e in result)/len(result)-v['mean_damage'])>1e-7:continue
        v['three_star_remaining']=mean([e['remaining'] for e in result if e['stars']==3])
        heatmap.append(dict(version=v['version'],results=[{k:e[k] for k in ['layout_id','stars','damage','remaining']} for e in result]))
    gaps=[]
    for v in validation:
        match=next((t for t in reversed(train) if t['version']<=v['version']),None)
        if match and match['three_star_rate'] is not None:gaps.append(dict(v,train_minus_validation=match['three_star_rate']-v['three_star_rate']))
    best=max(validation,key=lambda v:(v['three_star_rate'],v['mean_stars'],v['mean_damage']),default=None)
    last_update=max((e for e in events if e.get('event')=='update'),key=lambda e:(e['version'],e['timestamp']),default=None)
    return dict(label=ARMS[run.name],status=status,validation=validation,selected_rechecks=rechecks,best_observed_validation=best,
        train=train,ppo=ppo,speed=speed,waiting=waiting,generalization_gap=gaps,layout_evaluations=heatmap,
        worker_transitions=transitions,wait_usage=dict(cache.hist),last_update=last_update,final_summary=summary,
        config=dict(batch_battles=config.get('batch_battles'),minibatch_episodes=config.get('minibatch_episodes'),
            ppo_epochs=config.get('ppo_epochs'),target_kl=config.get('target_kl',.025),gae_lambda=config.get('gae_lambda'),
            reward_mode=config.get('reward_mode'),wait_ticks=config.get('wait_ticks',[8]),train_layouts=35,validation_layouts=8,test_layouts=7),
        integrity=dict(complete_training_batches=all(coverage),training_batches=len(train),journal_episodes=cache.episodes,
            journal_parse_errors=cache.errors,max_reward_sum_error=max([abs(e.get('reward_sum_error',0)) for e in events if e.get('event')=='episode'] or [0]),
            rejected_commands=sum(e.get('rejected_commands',0) for e in ppo),max_replay_log_ratio_error=max([e.get('replay_log_ratio_error') or 0 for e in ppo] or [0])),
        provenance=dict(metrics=str(run/'metrics.jsonl'),journal=str(run/'episodes.jsonl.gz'),
            latest_event_timestamp=max([e.get('timestamp',0) for e in events] or [0]),
            effective_train_battles=count,observed_train_episodes=sum(e.get('event')=='episode' and e.get('label')=='train' for e in events),
            observed_validation_episodes=sum(e.get('event')=='episode' and e.get('label')=='validation' for e in events)))


def write_png(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for name,r in rows.items():
        label='WAIT 8' if name.endswith('short-wait') else 'WAIT 8..2048'
        val=r['validation'];train=r['train']
        for ax,key,scale in [(axes[0,0],'three_star_rate',100),(axes[0,1],'mean_stars',1),(axes[0,2],'mean_damage',1)]:
            ax.plot([x['version'] for x in val],[x[key]*scale for x in val],'o-',label=label)
        for ax,key,group in [(axes[1,0],'mean_score',train),(axes[1,1],'sampling_bpm',r['speed']),(axes[1,2],'value_loss',r['ppo'])]:
            ax.plot([x['version'] for x in group],[x[key] for x in group],label=label)
    titles=['Validation three-star %','Validation mean stars','Validation damage %','Train terminal score / batch','Sampling battles/min','Critic value loss']
    for ax,title in zip(axes.flat,titles):ax.set(title=title,xlabel='PPO update');ax.grid(alpha=.2);ax.legend(fontsize=8)
    tmp=ROOT/'wait-comparison.tmp.png';fig.savefig(tmp,dpi=140);plt.close(fig);tmp.replace(ROOT/'wait-comparison.png')


def render():
    global LAST_DATA,LAST_SIGNATURE,LAST_PNG,LAST_PNG_SIGNATURE
    paths=[ROOT/name/file for name in ARMS for file in ['metrics.jsonl','episodes.jsonl.gz','status.json','summary.json']]
    signature=tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths if p.exists())
    if signature==LAST_SIGNATURE and LAST_DATA is not None:
        data=dict(LAST_DATA,updated=time.time())
        tmp=ROOT/'wait-comparison.tmp.json';tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False));tmp.replace(ROOT/'wait-comparison.json')
        if signature!=LAST_PNG_SIGNATURE and time.monotonic()-LAST_PNG>=30:
            write_png(data["runs"]);LAST_PNG=time.monotonic();LAST_PNG_SIGNATURE=signature
        return data
    rows={}
    for name in ARMS:
        run=ROOT/name
        if not (run/'metrics.jsonl').exists():continue
        cache=CACHES.setdefault(name,JournalCache(single_wait=name.endswith('short-wait'),max_batch=read_json(run/'config.json',{}).get('batch_battles',128)))
        rows[name]=summarize_run(run,cache)
    data=dict(schema_version=2,updated=time.time(),runs=rows,definitions=dict(
        train='One completed PPO sampling batch; latest record per update, matched process and input policy version; incomplete/repeated interrupted batches excluded.',
        train_battles='Cumulative completed-batch training episodes including initial critic calibration; excludes validation and uncommitted partial batches.',
        wall_minutes='Wall time since original run start, including pauses/restarts; process-local elapsed timers are not joined.',
        validation='Original8 held-out layouts; final selected-checkpoint reevaluation kept separately from chronological learning curve.',
        wait='Completed TRAIN batches only; duration composition conditional on choosing WAIT. Forced idle excluded.',
        cumulative_wait='All decoded journals, including validation/repeated sampling; retained only for legacy audits, not the learning charts.',
        smoothing='Frontend can show5-update moving average of train batches. Raw values always available. Validation is never smoothed.',
        ppo='PPO diagnostic loss/entropy are not direct attack quality. Explained variance uses old sampled critic predictions.',
        timing='Collection and optimizer durations are serial batch stages. Inference service time is inside collection and must not be added again.'))
    tmp=ROOT/'wait-comparison.tmp.json';tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False));tmp.replace(ROOT/'wait-comparison.json')
    LAST_DATA=data;LAST_SIGNATURE=signature
    if time.monotonic()-LAST_PNG>=30:
        write_png(rows);LAST_PNG=time.monotonic();LAST_PNG_SIGNATURE=signature
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');args=parser.parse_args()
    while True:
        started=time.monotonic()
        try:render()
        except Exception:
            import traceback
            traceback.print_exc()
        if args.once:break
        time.sleep(max(1,5-(time.monotonic()-started)))
