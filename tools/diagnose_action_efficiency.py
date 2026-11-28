"""Inspect recent legal action chains without penalizing waiting or changing reward."""
import gzip,json,time
from collections import deque,Counter,defaultdict
from pathlib import Path

def recent_training(path,limit=96):
    rows=deque(maxlen=limit)
    try:
        with gzip.open(path,'rt') as stream:
            for line in stream:
                try:e=json.loads(line)
                except json.JSONDecodeError:continue
                if e.get('label')=='train':rows.append(e)
    except (EOFError,OSError):pass
    return list(rows)

def summarize(rows):
    if not rows:return {}
    kinds=Counter();troop_counts=Counter();deployment_times=[];decisions=0;troop_commands=0;troop_actions=0
    for e in rows:
        last=0;kinds.update(e['action_counts']);decisions+=e['decisions']
        regular_ids={o['type_id'] for o in e['profile']['army'] if not o.get('siege',False)}
        for interval in e['journal']:
            if interval.get('forced'):continue
            commands=interval['commands'];kind=commands[0]['kind'] if commands else 'wait'
            if kind=='troop' and commands[0].get('data') in regular_ids:
                accepted=[c for c in commands if c['result']==0];troop_commands+=len(accepted);troop_actions+=1
                troop_counts[str(len(accepted))]+=1;last=max(last,interval['step']*.016)
        deployment_times.append(last)
    return dict(cases=len(rows),mean_score=sum(e['score'] for e in rows)/len(rows),mean_decisions=decisions/len(rows),
        mean_wall_seconds=sum(e['wall_seconds'] for e in rows)/len(rows),mean_units_per_troop_action=troop_commands/max(1,troop_actions),
        voluntary_wait_fraction=kinds['wait']/max(1,decisions),troop_batch_counts=dict(troop_counts),action_kind_counts=dict(kinds),
        mean_last_troop_deployment_seconds=sum(deployment_times)/len(rows))

def main():
    root=Path('runs/layout-exploration-20261116');jobs=json.loads((root/'jobs.json').read_text())['jobs'];reports=[]
    for job in jobs:
        directory=root/job['run'];rows=recent_training(directory/'episodes.jsonl.gz');by_th=defaultdict(list)
        for row in rows:by_th[row['profile']['townhall_level']].append(row)
        reports.append(dict(run=job['run'],overall=summarize(rows),by_townhall={str(th):summarize(es) for th,es in sorted(by_th.items())}))
    result=dict(timestamp=time.time(),scope='Last 96 train battles per active run; policies and layouts differ, so descriptive diagnostics only. Waiting remains a legal action.',runs=reports)
    (root/'action-efficiency-diagnostics.json').write_text(json.dumps(result,indent=2));print(json.dumps([dict(run=r['run'],**r['overall']) for r in reports],indent=2))
if __name__=='__main__':main()
