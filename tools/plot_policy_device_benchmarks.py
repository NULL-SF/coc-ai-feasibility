"""Plot recorded model device timings without modifying training artifacts."""
import json,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 root=Path('runs/device-throughput-20261117');inference=json.loads((root/'inference.json').read_text());update=json.loads((root/'update.json').read_text()) if (root/'update.json').exists() else dict(rows=[])
 fig,axes=plt.subplots(1,2,figsize=(13,5));groups={}
 for row in inference['rows']:groups.setdefault((row['device'],row['cpu_threads']),[]).append(row)
 for (device,threads),rows in groups.items():
  label=f'CPU {threads} threads' if device=='cpu' else device.upper();rows=sorted(rows,key=lambda r:r['batch'])
  axes[0].plot([r['batch'] for r in rows],[r['decisions_per_second'] for r in rows],marker='o',label=label)
 axes[0].set(xscale='log',yscale='log',xlabel='Inference batch size',ylabel='Decisions / second',title='Selected GRU: host observation to sampled action');axes[0].legend(fontsize=8,ncol=2);axes[0].grid(alpha=.2)
 rows=update['rows'];labels=[f"CPU {r['cpu_threads']}T" if r['device']=='cpu' else r['device'].upper() for r in rows]
 axes[1].bar(labels,[r['seconds_per_update'] for r in rows],color=['#64748b' if r['device']=='cpu' else '#0d9488' for r in rows]);axes[1].set(ylabel='Seconds / PPO update',title=f'Frozen native replay, same GRU architecture ({len(rows)}/9 devices/configs)');axes[1].tick_params(axis='x',rotation=45);axes[1].grid(axis='y',alpha=.2)
 fig.tight_layout();fig.savefig(root/'device-throughput.png',dpi=170)
 best=[]
 for batch in sorted({r['batch'] for r in inference['rows']}):
  rows=[r for r in inference['rows'] if r['batch']==batch];cpu=min((r for r in rows if r['device']=='cpu'),key=lambda r:r['seconds_per_batch']);gpu=[r for r in rows if r['device']!='cpu']
  best.append(dict(batch=batch,best_cpu_threads=cpu['cpu_threads'],best_cpu_seconds=cpu['seconds_per_batch'],gpu_seconds_range=[min(r['seconds_per_batch'] for r in gpu),max(r['seconds_per_batch'] for r in gpu)]))
 summary=dict(timestamp=time.time(),complete=len(inference['rows'])==45 and len(update['rows'])==9,inference=best,update=update['rows'],recommended_model_backend='cuda',recommended_inference_max_batch=32,production_runtime_changed=False,scope=inference['scope'])
 (root/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(dict(complete=summary['complete'],inference_rows=len(inference['rows']),update_rows=len(update['rows']))))
if __name__=='__main__':main()
