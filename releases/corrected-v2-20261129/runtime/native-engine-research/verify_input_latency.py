"""Verify input receipt while the original renderer lock is occupied."""
import json,time,threading
from engine_runtime import ROOT,OUT
from serve_original_battle import Battle
from probe_first_battle import SCENARIO

b=Battle()
try:
 case=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0]
 b.create(dict(case,layout=SCENARIO));result={}
 def submit():
  t=time.perf_counter()
  result['receipt']=b.enqueue([{'kind':'troop','data':4000000,'screen_x':200,'screen_y':400}])
  result['receipt_ms']=(time.perf_counter()-t)*1000
 with b.lock:
  b.set_playing({'playing':True,'demo':False})
  thread=threading.Thread(target=submit);thread.start();thread.join(timeout=.25)
  assert not thread.is_alive(),'Input receipt waits for the render lock'
  assert result['receipt_ms']<50,result
  assert not b.commands,'Native execution must remain on the battle thread'
 deadline=time.monotonic()+10
 while not b.commands and time.monotonic()<deadline:time.sleep(.01)
 b.set_playing({'playing':False})
 assert len(b.commands)==1 and b.commands[0]['result']==0,b.commands
 result.update(render_lock_occupied_on_receipt=True,original_command_result=0,original_projection_deferred=True)
 (ROOT/'android-runtime/input-lock-verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
finally:b.stop()
