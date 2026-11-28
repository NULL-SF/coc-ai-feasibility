"""Identify real observer virtual targets without replacing native callbacks."""
import json,time,hashlib
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record

SCRIPT=r'''
const base=Process.getModuleByName('libg.so').base,groups={},errors=[];let calls=0,changed=0;
const hook=Interceptor.attach(base.add(0xf0edc0),{onEnter(a){try{
 calls++;const p=a[0],old=[p.add(0x20).readS32(),p.add(0x24).readS32(),p.add(0x28).readS32()],next=[a[1].toInt32(),a[2].toInt32(),a[3].toInt32()];if(old.every((x,i)=>x===next[i]))return;changed++;
 const observer=p.add(0x10).readPointer();if(observer.isNull())return;const v=observer.readPointer(),methods=[0x20,0x28].map(s=>v.add(s).readPointer().sub(base).toInt32()),key=JSON.stringify(methods);
 if(!groups[key])groups[key]={methods,position_calls:0,plane_calls:0,owner_plus8_matches:0,sample_words:[0,8,16,24].map(o=>observer.add(o).readPointer().toString()),function_bytes:methods.map(o=>Array.from(new Uint8Array(base.add(o).readByteArray(64))))};
 const g=groups[key];g.position_calls++;g.plane_calls+=Number(old[2]!==next[2]);g.owner_plus8_matches+=Number(observer.add(8).readPointer().equals(p));
}catch(e){errors.push(String(e));}}});
rpc.exports={finish(){hook.detach();return {calls,changed,groups,errors};}};
'''

def main():
 root=Path('runs/layout-exploration-20261116');out=Path('runs/gpu-engine-prototype-20261117')
 e=torch.load(root/'feedforward-replay-native-fixture.pt',map_location='cpu',weights_only=False)['outcomes'][0];catalog=json.loads((root/'catalog.json').read_text());record=next(r for r in catalog['eligible'] if r['entry']['id']==e['layout_id']);scenario,profile=task_from_record(record,94000)
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  env.reset(scenario,attack_options=profile,army_plan=e['plan']);script=env.runtime.session.create_script(SCRIPT);script.load()
  for interval in e['journal']:
   if env.frame['ended']:break
   assert env.frame['step']==interval['step'];commands=[{k:v for k,v in c.items() if k in ('kind','data','x','y','level','offset')} for c in interval['commands']]
   result=env.advance(interval['ticks'],commands,endpoint_only=True);assert all(c['result']==0 for c in result['commands'])
  trace=script.exports_sync.finish();script.unload();ticks=env.frame['step'];outcome=env.stepper.exports_sync.battle_outcome(hex(env.env.level),hex(env.env.mode))
 assert not trace['errors'];assert ticks==e['ticks'] and outcome==e['outcome']
 dump=Path('native-engine-research/international-18.647.5/libg-init-memory.bin').read_bytes()
 for group in trace['groups'].values():
  for offset,code in zip(group['methods'],group['function_bytes']):assert bytes(code)==dump[offset:offset+64]
 report=dict(timestamp=time.time(),passed=True,native_ticks=ticks,terminal_exact=True,trace=trace,scope='Declared observer targets on changed real setter entries; callback bodies not intercepted or replaced. Original terminal checked; sample words are private research pointers, not policy inputs.')
 (out/'position-observer-dependencies.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(passed=True,native_ticks=ticks,calls=trace['calls'],changed=trace['changed'],groups=[dict(methods=[hex(a) for a in v['methods']],position_calls=v['position_calls'],plane_calls=v['plane_calls'],owner_plus8_matches=v['owner_plus8_matches']) for v in trace['groups'].values()])),flush=True)
if __name__=='__main__':main()
