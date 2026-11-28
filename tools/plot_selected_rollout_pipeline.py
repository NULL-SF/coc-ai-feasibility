"""Plot completed paired sampling measurements, including partial progress."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 root=Path('runs/selected-rollout-throughput-20261117');r=json.loads((root/'progress.json').read_text());rows=r['results'];fig,axes=plt.subplots(1,2,figsize=(11,4.5))
 workers=[x for x in rows if x['stage']=='worker_screen'];axes[0].plot([x['workers'] for x in workers],[x['battles_per_minute'] for x in workers],marker='o');axes[0].set(xlabel='CPU rollout processes',ylabel='Battles / minute',title='Selected GRU, worker screening (one trial/config)')
 waits=[x for x in rows if x['stage']=='wait_confirmation']
 for wait in sorted({x['wait_seconds'] for x in waits}):
  values=[x['battles_per_minute'] for x in waits if x['wait_seconds']==wait];axes[1].scatter([wait*1000]*len(values),values,color='#0d9488');axes[1].plot([wait*1000],[sum(values)/len(values)],marker='_',ms=20,color='black')
 axes[1].set(xlabel='Inference grouping wait (ms)',ylabel='Battles / minute',title='Paired wait sweep (ABCCBA)')
 for ax in axes:ax.grid(alpha=.2)
 fig.suptitle(f"Original CPU engine + GPU actor | {r['stage']} | {r['physical_battles']} battles",fontsize=10);fig.tight_layout();fig.savefig(root/'sampling-throughput.png',dpi=170)
 print(json.dumps(dict(stage=r['stage'],results=len(rows),physical_battles=r['physical_battles'],complete=r['complete'])))
if __name__=='__main__':main()
