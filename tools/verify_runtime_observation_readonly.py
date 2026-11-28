"""Private native health-list oracle and non-mutating observer checksum check."""
import json
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from coc_battle.unified_battle import UnifiedBattle
from coc_battle.native_runtime_observation import SOURCE
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from tools.host_bionic_service import HostBionicService
from tools.verify_unified_native import choose

def main():
 out=ROOT/'runs/runtime-observation-20261123'
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  s,_=make_task(budget=6);b=UnifiedBattle(env,s,permanent_attack_profile(18),dict(army=[dict(type_id=4000000,count=8)],spells=[dict(type_id=26000002,count=1)]))
  for op,kw in [('deploy_troop',dict(quantity=8)),('cast_spell',dict(resource=26000002)),('wait',dict(quantity=80))]:
   o=b.observation();b.apply(o,choose(o,op,**kw))
  checksum=lambda:env.runtime.call(0x1031c60,env.env.mode,0,1,1)&0xffffffff
  before=checksum();states=[];times=[]
  for _ in range(20):
   start=time.perf_counter();states.append(env.policy_state());times.append(time.perf_counter()-start)
  assert checksum()==before
  assert all(s==states[0] for s in states)
  script=env.runtime.session.create_script("const pb=Process.getModuleByName('libg.so').base;const policyTriggered=new Set();const policyAbilityComponent=new NativeFunction(pb.add(0xf0f390),'pointer',['pointer']);\n"+SOURCE+r'''
  rpc.exports={health(){
   const o=Memory.alloc(0x300),hp=Memory.alloc(0x140),values=Memory.alloc(8),timers=Memory.alloc(8),delays=Memory.alloc(8);
   o.writeByteArray(new Uint8Array(0x300));hp.writeByteArray(new Uint8Array(0x140));
   o.add(0x48).writePointer(hp);o.add(0x34).writeU32(4);hp.writePointer(pb.add(0x1862e50));hp.add(8).writePointer(o);
   for(const [off,p] of [[0x68,values],[0x78,timers],[0x88,delays]]){hp.add(off).writePointer(p);hp.add(off+8).writeS32(2);hp.add(off+12).writeS32(2);}
   values.writeS32(30);values.add(4).writeS32(100);timers.writeS32(2);timers.add(4).writeS32(3);delays.writeS32(0);delays.add(4).writeS32(1);
   const tick=new NativeFunction(pb.add(0x1077740),'void',['pointer']);let out=[];
   for(let i=0;i<4;i++){let row={kind:0,data:0};runtimeProperties(o,row);out.push(row.runtime_effects);if(i<3)tick(hp.add(0x68));}return out;
  }};''');script.load()
  health=script.exports_sync.health();script.unload()
  assert [e['attributes']['effect_remaining_ticks'] for e in health[0]]==[2,3]
  assert [e['attributes']['effect_remaining_ticks'] for e in health[1]]==[1,2]
  assert [e['attributes']['effect_activation_delay_ticks'] for e in health[1]]==[0,0]
  assert len(health[3])==1 and health[3][0]['attributes']['health_reduction_value']==100
  assert checksum()==before
  report=dict(passed=True,observer_calls=20,checksum=before,observer_seconds_median=sorted(times)[len(times)//2],observer_seconds_max=max(times),health_list=health,scope='Read-only actual scene observation plus original native list updates on private test allocations; no battle writes')
  (out/'readonly.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
