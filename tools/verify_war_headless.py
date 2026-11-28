"""Compare every no-render war tick with the original visual component."""
import sys,gzip,json,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from coc_battle import HeadlessBattle
from coc_battle._legacy import ROOT


def run():
 target=ROOT/'android-runtime/war-audit'
 reference=json.load(gzip.open(target/'visual-reference.json.gz','rt'))
 assert reference['frames'][-1]['destruction']>0,'Need completed positive war visual reference'
 report={'passed':False,'official_client_reference':False};reset_started=time.perf_counter()
 with HeadlessBattle(backend='android') as b:
  first=b.reset(reference['scenario']);report['reset_seconds']=time.perf_counter()-reset_started
  assert first['mode_info']['native_level_mode']==5
  assert not any(n in sys.modules for n in ['serve_original_battle','native_scene_session','render_original_scene','live_video_transport'])
  assert b.runtime.read64(b.runtime.base+0x195c078)==0
  frames=[first['state']];began=time.perf_counter()
  while not frames[-1]['ended']:
   k=frames[-1]['step'];assert k<16000
   batch=b.advance(120,[dict(a,offset=a['step']-k) for a in reference['scenario']['actions'] if k<=a['step']<k+120]);frames.extend(batch['frames'])
  elapsed=time.perf_counter()-began
  assert frames==reference['frames'],next((i for i,(x,y) in enumerate(zip(frames,reference['frames'])) if x!=y),'length mismatch')
  report.update(passed=True,mode=first['mode_info'],complete_equal_frames=len(frames),step=frames[-1]['step'],damage=frames[-1]['destruction'],advance_seconds=elapsed,ticks_per_second=frames[-1]['step']/elapsed,no_stage=True)
 report['source_sha256']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['coc_battle/environment.py','native-engine-research/original_battle_mode.py']}
 (target/'headless-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':run()
