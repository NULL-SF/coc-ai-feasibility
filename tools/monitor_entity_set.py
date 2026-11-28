"""Publish a compact live dashboard from an entity-set run's durable logs."""
import json, os, time
from pathlib import Path

run = Path(os.environ.get('COC_ENTITY_MONITOR_RUN', Path(__file__).resolve().parents[1] / 'runs/entity-set-autonomous-20261121'))
metrics = run / 'metrics.jsonl'
offset = 0
partial = ''
updates, validations, greedy_validations, evaluation_speeds = [], [], [], []
last = {}
batch_damage, batch_count = 0., 0
completed_train_battles = 0
first_timestamp = None

def read(name, default=None):
    try: return json.loads((run / name).read_text())
    except (OSError, ValueError): return default

while True:
    if metrics.exists():
        with metrics.open() as f:
            f.seek(offset); chunk = f.read(); offset = f.tell()
        lines = (partial + chunk).split('\n'); partial = lines.pop()
        for line in lines:
            try: row = json.loads(line)
            except ValueError: continue
            kind = row.get('event')
            if first_timestamp is None: first_timestamp = row.get('timestamp', 0)
            row['elapsed'] = max(0, row.get('timestamp', first_timestamp) - first_timestamp)
            if kind == 'batch_start': batch_damage, batch_count = 0., 0
            if kind == 'episode' and row.get('label') == 'train':
                batch_damage += row.get('damage', 0); batch_count += 1
            if kind in ('update', 'validation', 'validation-greedy', 'sampler', 'draft_sampler', 'group_relative', 'army_diversity', 'batch_start'):
                last[kind] = row
            if kind == 'update':
                completed_train_battles += row.get('episodes', 0)
                updates.append(dict(row, train_damage=batch_damage / batch_count if batch_count else None,
                                    train_battles=completed_train_battles,
                                    group_relative=last.get('group_relative'), army_diversity=last.get('army_diversity')))
                batch_damage, batch_count = 0., 0
            if kind == 'validation': validations.append(dict({k:row.get(k) for k in ('version','elapsed','mean_stars','mean_damage','three_star_rate','cases','townhall_macro')},train_battles=completed_train_battles))
            if kind == 'validation-greedy':
                last['greedy_validation'] = row
                greedy_validations.append(dict({k:row.get(k) for k in ('version','elapsed','mean_stars','mean_damage','three_star_rate','cases','townhall_macro')},train_battles=completed_train_battles))
            if kind == 'evaluation_sampler' and row.get('split') == 'validation' and not row.get('greedy') and row.get('seconds',0)>0:
                last['evaluation_sampler'] = row
                evaluation_speeds.append(dict(version=row['version'],elapsed=row['elapsed'],train_battles=completed_train_battles,cases=row['cases'],seconds=row['seconds'],battles_per_minute=60*row['cases']/row['seconds']))
    launch = read('launch.json', {})
    pid = launch.get('pid')
    try:
        state = Path(f'/proc/{pid}/stat').read_text().split()[2] if pid else None
        alive = state not in (None, 'Z', 'X')
    except OSError: alive = False
    data = dict(updated_at=time.time(), pid=pid, alive=alive, status=read('status.json', {}), config=read('config.launch.json', {}),
                failure=read('failure.json'), summary=read('summary.json'), latest=last,
                updates=updates, validations=validations, greedy_validations=greedy_validations, evaluation_speeds=evaluation_speeds)
    tmp = run / 'monitor.json.tmp'; tmp.write_text(json.dumps(data, ensure_ascii=False)); os.replace(tmp, run / 'monitor.json')
    if not alive and (data['failure'] or data['summary']): break
    time.sleep(5)
