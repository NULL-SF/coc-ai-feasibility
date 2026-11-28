"""Independent-process reset verification against the complete observed trace."""
import json, subprocess, sys, time
from pathlib import Path
from engine_runtime import OUT
expected=json.loads((OUT/'minimal-battle.json').read_text())
rows=[]; began=time.monotonic()
for i in range(100):
 subprocess.run([sys.executable,str(Path(__file__).with_name('run_minimal_battle.py')),'--label','repeat-temporary'],check=True,stdout=subprocess.DEVNULL)
 got=json.loads((OUT/'repeat-temporary.json').read_text())
 stable=all(got.get(k)==expected.get(k) for k in ('trace_sha256','commands','completed_battle','end_step','final_destruction','army_remaining')) and not got.get('error')
 rows.append({'run':i+1,'matches':stable,'trace_sha256':got.get('trace_sha256'),'battle_seconds':got.get('elapsed_seconds')})
 (OUT/'battle-repeatability.json').write_text(json.dumps({'reset_method':'fresh process and immutable initialized checkpoint','expected_trace_sha256':expected['trace_sha256'],'runs':rows,'passed':all(x['matches'] for x in rows),'complete':len(rows)==100,'wall_seconds':time.monotonic()-began},indent=2))
 if not stable: raise RuntimeError(f'Trace mismatch in run {i+1}')
 if (i+1)%10==0: print(i+1,flush=True)
(OUT/'repeat-temporary.json').unlink()
