"""Native manual End Battle confirmation must be removed before settlement."""
import json,time,hashlib
from engine_runtime import ROOT,OUT
from probe_first_battle import SCENARIO
from serve_original_battle import Battle

def run(b):
 s=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0];s['layout']=SCENARIO
 b.create(s);b.advance({'steps':120,'actions':[dict(a,offset=a['step']) for a in s['actions']]})
 def tap(x,y):return b.touch({'kind':'tap','x':x,'y':y,'battle_id':b.battle_id,'camera_revision':b.camera_revision})
 tap(80,558)
 time.sleep(.4)
 assert any(w['vtable']=='0x180c258' for w in b.stepper.exports_sync.inspect_battle_windows())
 before=b.env.step_index;tap(760,450)
 assert b.frames[-1]['ended'] and b.env.step_index==before+1, (b.env.step_index,b.stepper.exports_sync.inspect_battle_windows(),b.commands[-1])
 assert b.commands[-1]['command_type']==7075 and b.commands[-1]['result']==0
 state=b.observe();began=time.monotonic()
 while True:
  if b.error:raise RuntimeError(b.error)
  windows=b.stepper.exports_sync.inspect_battle_windows()
  result=b.stepper.exports_sync.inspect_settlement()
  if not windows and result['visible']:break
  assert time.monotonic()-began<12,(windows,result)
  time.sleep(.05)
 time.sleep(8)
 with b.lock:
  b.image();assert b.observe()==state
  assert not b.stepper.exports_sync.inspect_battle_windows()
  assert len(b.frames)==len(b.packed_frames)==b.env.step_index+1
  (ROOT/'android-runtime/settlement-audit/manual-end-confirmation.jpg').write_bytes(b.jpeg)
 report={'passed':True,'original_end_command':7075,'step':b.env.step_index,'native_confirmation_removed':True,'original_result_visible':True,'all_ticks_retained':True,'combat_state_unchanged_after_result':True,'official_client_reference':False,'source_sha256':{n:hashlib.sha256((ROOT/'native-engine-research'/n).read_bytes()).hexdigest() for n in ('original_combat_hud.py','serve_original_battle.py')}}
 (ROOT/'android-runtime/settlement-audit/manual-end-confirmation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
 return report
if __name__=='__main__':
 b=Battle()
 try:run(b)
 finally:b.original_controls=False;b.stop()
