"""Plot recorded joint-training metrics, including CPU rollout throughput."""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(directory):
    rows = []
    for line in (directory/'metrics.jsonl').read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    updates = [r for r in rows if r['event'] == 'update']
    config = json.loads((directory/'config.json').read_text())
    # Periodic monitoring uses a fixed subset; final evaluation uses all
    # validation layouts and must not be spliced into the same curve.
    validation = [r for r in rows if r['event'] == 'validation'
                  and r.get('cases') == config['eval_cases']]
    if not updates:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes[0, 0].plot([r['version'] for r in updates], [r['train_score'] for r in updates], label='Training batch')
    if validation:
        axes[0, 0].plot([r['version'] for r in validation], [r['mean_score'] for r in validation], 'o-', label='Fixed validation')
    axes[0, 0].set(title='Terminal reward', ylabel='Mean reward')
    axes[0, 0].legend()
    for ax, key, title, limit in ((axes[0, 1], 'mean_stars', 'Validation stars', (0, 3)),
                                 (axes[1, 0], 'mean_damage', 'Validation destruction (%)', (0, 100))):
        if validation:
            ax.plot([r['version'] for r in validation], [r[key] for r in validation], 'o-')
        else:
            ax.text(.5, .5, 'Waiting for validation', ha='center', transform=ax.transAxes)
        ax.set(title=title, ylim=limit)
    axes[1, 1].plot([r['version'] for r in updates], [r['battles_per_minute'] for r in updates], label='Rollout collection')
    axes[1, 1].plot([r['version'] for r in updates],
                    [60*r['episodes']/(r['collection_seconds']+r['optimizer_seconds']) for r in updates],
                    label='Collection + PPO update')
    axes[1, 1].set(title='Training throughput', ylabel='Battles / minute')
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.set_xlabel('PPO version'); ax.grid(alpha=.2)
    fig.suptitle('CPU battle simulation | CUDA model | Shared backbone and joint PPO')
    for extension in ('png', 'svg'):
        temporary = directory/f'live-curves.tmp.{extension}'
        fig.savefig(temporary, dpi=150)
        temporary.replace(directory/f'live-curves.{extension}')
    plt.close(fig)
    summary = dict(completed_new_updates=len(updates), latest_update=updates[-1],
                   latest_validation=validation[-1] if validation else None,
                   source=str(directory/'metrics.jsonl'))
    temporary = directory/'live-summary.json.tmp'
    temporary.write_text(json.dumps(summary, indent=2)+'\n')
    temporary.replace(directory/'live-summary.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--watch-pid', type=int)
    a = p.parse_args()
    while True:
        render(a.directory)
        if not a.watch_pid or not Path(f'/proc/{a.watch_pid}').exists():
            break
        time.sleep(30)
