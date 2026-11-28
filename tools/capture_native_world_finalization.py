"""Entry-only original whole-world finalization/score/lifecycle oracle."""
import argparse
import gzip
import json
import time
from pathlib import Path

import torch

from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record

SCRIPT=r'''
const base=Process.getModuleByName('libg.so').base;
let tick=0,sequence=0;const events=[],stack=[],hooks=[];
function words(p,n){return Array.from(new Int32Array(p.readByteArray(n)));}
function snapshot(w){const score=w.add(0x40).readPointer();return {world:words(w,0x800),score:score.isNull()?null:words(score,0x1d8),mode:words(w.add(0x58).readPointer(),0x80)};}
function buildings(w){
 const village=w.add(0x420).readS32(),manager=w.add(0x68+village*8).readPointer(),list=manager.readPointer(),n=list.add(12).readS32(),rows=[];
 for(let i=0;i<n;i++){const o=list.readPointer().add(i*8).readPointer(),hp=o.add(0x48).readPointer(),data=o.add(0x18).readPointer(),meta=data.add(0x360).readPointer();rows.push({owner:o.toString(),id:o.add(0x30).readS32(),fields:[o.add(0x34).readS32(),+!hp.isNull(),hp.isNull()?0:hp.add(0x20).readS32(),meta.add(0x71).readU8()]});}
 return rows;
}
hooks.push(Interceptor.attach(base.add(0x102eb00),{onEnter(){tick++;}}));
hooks.push(Interceptor.attach(base.add(0xf98f90),{onEnter(args){this.w=args[0];this.id=sequence++;this.record={worldRef:this.w.toString(),helperStack:[],nextCallId:0,id:this.id,type:'world-finalize',parent:stack.length?stack[stack.length-1].id:null,tick,before:snapshot(this.w),buildings:buildings(this.w),calls:[]};events.push(this.record);stack.push(this.record);},onLeave(){if(stack.pop()!==this.record)throw Error('Finalization nesting mismatch');if(this.record.helperStack.length)throw Error('Unfinished helper calls');this.record.after=snapshot(this.w);delete this.record.helperStack;delete this.record.nextCallId;}}));
const functions=[0xd79c80,0xf98e80,0xd515f0,0xf3b1c0,0xe716a0,0xecbfb0,0xd54900,0xd54a00,0xd55660,0xf772b0,0xd51d00,0xf77d60,0xf99840,0xf12a40,0xd54350,0xd55810,0xd87750,0xeed140,0xeed400];
for(const offset of functions)hooks.push(Interceptor.attach(base.add(offset),{onEnter(args){if(!stack.length)return;this.parent=stack[stack.length-1];this.call={id:this.parent.nextCallId++,parentCall:this.parent.helperStack.length?this.parent.helperStack[this.parent.helperStack.length-1]:null,fn:'0x'+offset.toString(16),object:args[0].toString(),argument:args[1].toInt32(),argumentRef:args[1].toString(),argument2:args[2].toInt32()};
 this.parent.helperStack.push(this.call.id);
 this.call.queryInputs=nqPacket(offset,args);
 if(offset===0xf12a40)this.call.queueInputs=nqQueues(args[0]);
 if(offset===0xd79c80&&this.call.parentCall===null){this.parent.endingInputs=nweEnding(ptr(this.parent.worldRef));this.parent.endingBefore=snapshot(ptr(this.parent.worldRef));}
 if(offset===0xf98e80)this.call.presenceInputs=nrPresence(args[0]);
 this.parent.calls.push(this.call);
},onLeave(retval){if(this.call){if(this.parent.helperStack.pop()!==this.call.id)throw Error('Helper call nesting mismatch');this.call.result={pointer:retval.toString(),signed:retval.toInt32()};if(this.call.fn==='0xf12a40')this.call.queueAfter=words(ptr(this.call.object),0x400);}}}));
rpc.exports={finish(){for(const h of hooks)h.detach();if(stack.length)throw Error('Incomplete finalization');return {ticks:tick,events,resourceGraph:nrGraph()};}};
'''


def main():
    root=Path('runs/layout-exploration-20261116');out=Path('runs/gpu-engine-implementation-20261117');p=argparse.ArgumentParser();p.add_argument('--fixture',type=Path,default=root/'feedforward-replay-native-fixture.pt');p.add_argument('--index',type=int,default=0);args=p.parse_args()
    entry=torch.load(args.fixture,map_location='cpu',weights_only=False)['outcomes'][args.index];catalog=json.loads((root/'catalog.json').read_text());record=next(r for r in catalog['eligible'] if r['entry']['id']==entry['layout_id']);scenario,_=task_from_record(record,94000)
    dump=Path('native-engine-research/international-18.647.5/libg-init-memory.bin').read_bytes()
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        env.reset(scenario,attack_options=entry['profile'],army_plan=entry['plan'])
        for a,b in [(0xf98f90,0xf997c4),(0xd87540,0xd87563),(0xd87490,0xd874ab),(0xd87750,0xd877ee)]:assert env.runtime.mem_read(env.runtime.base+a,b-a)==dump[a:b]
        source=Path('tools/native_resource_snapshot.js').read_text()+Path('tools/native_world_end_snapshot.js').read_text()+Path('tools/native_ending_queries_snapshot.js').read_text()+SCRIPT
        script=env.runtime.session.create_script(source);errors=[];script.on('message',lambda m,data:errors.append(m) if m.get('type')=='error' else None);script.load()
        try:
            for interval in entry['journal']:
                if env.frame['ended']:break
                assert env.frame['step']==interval['step']
                commands=[{k:v for k,v in c.items() if k in ('kind','data','x','y','level','offset')} for c in interval['commands']]
                result=env.advance(interval['ticks'],commands,endpoint_only=True);assert all(c['result']==0 for c in result['commands'])
            outcome=env.stepper.exports_sync.battle_outcome(hex(env.env.level),hex(env.env.mode));assert outcome==entry['outcome'] and env.frame['step']==entry['ticks']
            trace=script.exports_sync.finish()
        finally:script.unload()
    assert not errors,errors;assert trace['ticks']==entry['ticks']
    suffix=f'{args.fixture.stem}-{args.index}'
    with gzip.open(out/f'native-world-finalization-trace-{suffix}.json.gz','wt') as f:json.dump(trace,f,separators=(',',':'))
    report=dict(timestamp=time.time(),passed=True,fixture=str(args.fixture),index=args.index,ticks=trace['ticks'],calls=len(trace['events']),terminal_outcome_unchanged=True,scope='Whole original world finalization before/after, raw building inputs, score/mode fields and original helper call order/results. Not a GPU battle.')
    (out/f'native-world-finalization-audit-{suffix}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
