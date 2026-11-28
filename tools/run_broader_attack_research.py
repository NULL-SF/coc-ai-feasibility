"""Continue the predeclared coverage experiment after native corpus verification."""
import json,time,subprocess,sys
from pathlib import Path
import psutil
ROOT=Path('runs/attack-model-research-20261119-max');CORPUS=ROOT/'corpus427';OUT=ROOT/'broader-resource-controllers'
def write(value):
 path=ROOT/'broader-study-status.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)
def main():
 write(dict(state='waiting-for-native-corpus',next='Repeat the same nested resource-controller controls with all freshly verified TRAIN successes,32balanced training audit maps and full97 validation. No new arbitrary architecture.'))
 while not (CORPUS/'summary.json').exists():
  running=any('tools.build_max_attack_corpus' in (p.info.get('cmdline') or []) for p in psutil.process_iter(['cmdline']))
  if not running:
   write(dict(state='corpus-preparation-stopped',reason='Native corpus process is absent and no completed corpus summary exists; inspect logs before continuing.'));return
  time.sleep(30)
 summary=json.loads((CORPUS/'summary.json').read_text());assert summary['maps']==427 and summary['fresh_three_star_maps']>20
 command=[sys.executable,'-u','-m','tools.study_max_resource_controllers','--teacher-dir',str(CORPUS),'--output',str(OUT),'--train-eval-maps','32'];write(dict(state='running-matched-broader-data-study',fresh_native_teacher_maps=summary['fresh_three_star_maps'],command=command))
 with (ROOT/'broader-resource-controllers.log').open('w') as log:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
 if result.returncode:write(dict(state='failed',returncode=result.returncode,log=str(ROOT/'broader-resource-controllers.log')));return
 write(dict(state='complete',summary=str(OUT/'summary.json'),next='Compare broad-data native outcomes and failure strata before integrating any architecture or starting another change. Test split and production model remain untouched.'))
if __name__=='__main__':main()
