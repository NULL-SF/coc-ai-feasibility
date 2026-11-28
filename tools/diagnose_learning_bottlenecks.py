"""Describe learning and execution bottlenecks from recorded training evidence."""
import argparse,gzip,json,time
from collections import defaultdict
from pathlib import Path

def episodes(path):
    if not path.exists():return
    try:
        with gzip.open(path,'rt') as stream:
            for line in stream:
                try:yield json.loads(line)
                except json.JSONDecodeError:continue
    except (EOFError,OSError):return # Live gzip writers may not have closed their final member.

def main(root):
    report=dict(timestamp=time.time(),runs=[])
    names=['ff-mc','gru-mc','ff-full-prior']+sorted(p.name for p in root.glob('arch-*') if p.is_dir())
    for name in names:
        directory=root/name
        if not (directory/'metrics.jsonl').exists():continue
        events=[]
        for line in (directory/'metrics.jsonl').read_text().splitlines():
            try:events.append(json.loads(line))
            except json.JSONDecodeError:pass
        updates=[e for e in events if e['event']=='update'];joint=[e for e in updates if e['transitions'].get('draft',0)>0]
        val=[e for e in events if e['event']=='validation' and e.get('cases')==18]
        selected=json.loads((directory/'summary.json').read_text())['selected_version'] if (directory/'summary.json').exists() else (max(val,key=lambda e:e['mean_score'])['version'] if val else 0)
        groups=defaultdict(list)
        for episode in episodes(directory/'episodes.jsonl.gz'):
            if episode['label']=='validation' and episode['version']==selected:
                groups[str(episode['profile']['townhall_level'])].append(episode)
        by_th={}
        for th,es in groups.items():
            def mean(fn):return sum(fn(e) for e in es)/len(es)
            by_th[th]=dict(cases=len(es),stars=mean(lambda e:e['stars']),damage=mean(lambda e:e['damage']),
                planned_army_fraction=mean(lambda e:e['population']/max(1,e['profile']['capacities']['army_housing'])),
                hero_fraction=mean(lambda e:sum(h['count'] for h in e['plan']['heroes'])/max(1,e['profile']['capacities']['hero_slots'])),
                planned_spells=mean(lambda e:sum(s['count'] for s in e['plan']['spells'])),
                wait_fraction=mean(lambda e:e['action_counts']['wait']/max(1,e['decisions'])))
        recent=updates[-5:]
        def avg(k):return sum(e[k] for e in recent)/max(1,len(recent))
        report['runs'].append(dict(run=name,updates=len(updates),physical_train_battles=sum(e['episodes'] for e in updates),
            kl_stopped_updates=sum(e['kl_early_stop'] for e in updates),joint_updates=len(joint),
            zero_parameter_updates=sum(e['parameter_delta_norm']==0 for e in updates),
            zero_draft_updates=sum(e['parameter_deltas']['draft']==0 for e in joint),
            recent_collection_seconds=avg('collection_seconds'),recent_optimizer_seconds=avg('optimizer_seconds'),
            optimizer_fraction=avg('optimizer_seconds')/max(1e-9,avg('collection_seconds')+avg('optimizer_seconds')),
            selected_version=selected,selected_validation_by_townhall=by_th))
    hardware=[]
    for line in (root/'hardware.jsonl').read_text().splitlines():
        try:hardware.append(json.loads(line))
        except json.JSONDecodeError:pass
    if hardware:
        recent=[e for e in hardware if e['timestamp']>=hardware[-1]['timestamp']-180]
        report['gpu_last_3_minutes']={str(i):sum(g['utilization'] for e in recent for g in e['gpus'] if g['index']==i)/len(recent) for i in range(5)}
    (root/'learning-bottlenecks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);main(parser.parse_args().root)
