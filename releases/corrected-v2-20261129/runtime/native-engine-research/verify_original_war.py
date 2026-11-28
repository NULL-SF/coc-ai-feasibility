"""Native war mode, original input, deterministic resets and direct regression."""
from copy import deepcopy
import gzip,hashlib,json,time
from engine_runtime import OUT,ROOT
from serve_original_battle import Battle
from verify_original_controls import card_click,world_click
from probe_first_battle import SCENARIO


def run():
 target=ROOT/'android-runtime/war-audit';target.mkdir(exist_ok=True)
 report={'passed':False,'official_client_reference':False,'cycles':[]};b=Battle()
 try:
  war=json.loads((OUT/'th11-clan-war.json').read_text())
  traces=[]
  for cycle in range(2):
   b.create(war);b.camera({'op':'fit'})
   assert b.env.mode_info['native_level_mode']==5
   if cycle==0:
    before=b.observe();card_click(b,4000013);assert b.observe()==before
    world_click(b,1,24)
    assert b.commands[-1]['command_type']==7885 and b.commands[-1]['result']==0,b.commands
    report['manual_deployment']=deepcopy(b.commands[-1]);b.create(war);b.camera({'op':'fit'})
   if cycle==0:(target/'initial-ready.jpg').write_bytes(b.jpeg)
   while not b.frames[-1]['ended']:
    k=b.env.step_index;assert k<16000
    b.advance({'steps':120,'actions':[dict(a,offset=a['step']-k) for a in war['actions'] if k<=a['step']<k+120]})
   assert b.frames[-1]['destruction']>0
   assert len(b.frames)==len(b.packed_frames)==b.env.step_index+1
   traces.append(deepcopy(b.frames))
   if cycle==0:
    with gzip.open(target/'visual-reference.json.gz','wt') as f:json.dump({'scenario':war,'frames':b.frames,'commands':b.commands},f,separators=(',',':'))
   before=b.observe();count=len(b.frames);time.sleep(9)
   with b.lock:
    b.image();native=b.stepper.exports_sync.inspect_settlement()
    assert native['visible'] and native['native_damage']==before['destruction']
    assert b.observe()==before and len(b.frames)==count
    (target/f'result-cycle{cycle}.jpg').write_bytes(b.jpeg)
   row={'cycle':cycle,'mode':b.env.mode_info,'step':b.env.step_index,'damage':before['destruction'],'complete_frames':count,'native_result':native,'creation':b.creation_info['mode']};report['cycles'].append(row);print('WAR_CYCLE',json.dumps(row),flush=True)
  assert traces[0]==traces[1],'War resident reset changed complete trace'
  report['repeat_trace_equal']=len(traces[0])
  direct=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0];direct['layout']=SCENARIO;b.create(direct)
  reference=json.load(gzip.open(OUT/'matrix/baseline.run1.json.gz','rt'))['frames']
  while not b.frames[-1]['ended']:
   k=b.env.step_index;b.advance({'steps':120,'actions':[dict(a,offset=a['step']-k) for a in direct['actions'] if k<=a['step']<k+120]})
  assert b.frames==reference
  report.update(passed=True,direct_regression_frames=len(reference))
 finally:
  b.original_controls=False;b.stop()
  report['source_sha256']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['native-engine-research/original_battle_mode.py','native-engine-research/native_scene_battle.py','coc_battle/environment.py','native-engine-research/serve_original_battle.py','frontend/original.js']}
  (target/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
 print('WAR_VERIFIED',flush=True)

if __name__=='__main__':run()
