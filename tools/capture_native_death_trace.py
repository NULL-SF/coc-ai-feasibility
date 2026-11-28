"""Entry-only full battle death dispatch/lifecycle trace from original libg."""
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
rpc.exports={ready(){return typeof rpc.exports.finish==='function';}};
let tick=0,sequence=0;const events=[],stack=[],hooks=[],ownerHooks=new Map();
function words(p,n){return Array.from(new Int32Array(p.readByteArray(n)));}
function address(p){return p.sub(base).toString();}
const ownerDetails=__OWNER_DETAILS__,ownerDirectSites=new Map(__OWNER_SITES__),ownerStack=[],dependencyHooks=[],unhookedDependencies=[];
function ownerContext(p){const w=p.add(8).readPointer(),score=w.add(0x40).readPointer(),manager=w.add(0x68+p.add(0x2c).readS32()*8).readPointer();return {worldRef:w.toString(),world:words(w,0x800),scoreRef:score.toString(),score:score.isNull()?null:words(score,0x1d8),managerRef:manager.toString(),manager:manager.isNull()?null:words(manager,0x400)};}
const globalConfig=new NativeFunction(base.add(0xe88b30),'pointer',[]);
function retargetContext(p){
 const owner=p.add(8).readPointer(),manager=owner.add(0xd0).readPointer(),active=!manager.isNull()&&(owner.add(0x34).readU32()&0x80000)!==0;
 const data=new Map();function source(q){if(q.isNull())return null;const key=q.toString();if(!data.has(key)){const fn=q.readPointer().add(0x38).readPointer();data.set(key,{pointer:key,block:q.add(0x71).readU8(),kind_field:q.add(0x1c).readS32(),method:address(fn),code:Array.from(new Uint8Array(fn.readByteArray(16))).map(x=>x.toString(16).padStart(2,'0')).join('')});}return key;}
 const original=source(p.add(0x228).readPointer()),effects=[];
 if(active){const n=manager.add(0x24).readS32(),buf=manager.add(0x18).readPointer();for(let i=0;i<n;i++){const e=buf.add(i*8).readPointer(),d=e.add(8).readPointer(),enabled=e.add(0xb9).readU8(),lo=d.isNull()?0:d.add(0xe0).readS32(),hi=d.isNull()?0:d.add(0xe4).readS32();effects.push([enabled,lo,hi,enabled&&(lo&0x40000)!==0?source(d.add(0x40).readPointer()):null]);}}
 return {base:original,modifier_active:+active,effects,data:Array.from(data.values()),default_delay:globalConfig().add(0x654).readS32()};
}
function addOwner(fn){const key=fn.toString();if(ownerHooks.has(key))return;const bytes=fn.equals(base.add(0xf03ec0))?0x240:fn.equals(base.add(0xf08e40))?0x208:0x100;
 const hook=Interceptor.attach(fn,{onEnter(args){if(!stack.length)return;this.p=args[0];this.record={id:sequence++,type:'owner-death',parent:stack[stack.length-1],tick,owner:this.p.toString(),fn:address(fn),before:words(this.p,bytes)};if(ownerDetails){this.record.context_before=ownerContext(this.p);ownerStack.push(this.record.id);}events.push(this.record);},onLeave(){if(this.record){this.record.after=words(this.p,bytes);if(ownerDetails){this.record.context_after=ownerContext(this.p);if(ownerStack.pop()!==this.record.id)throw Error('Owner stack mismatch');}}}});ownerHooks.set(key,hook);
}
if(ownerDetails){for(const [key,target] of new Map(__OWNER_TARGETS__)){try{dependencyHooks.push(Interceptor.attach(base.add(target),{
 onEnter(args){if(!ownerStack.length)return;const callsite=this.returnAddress.sub(base).toString();if(ownerDirectSites.get(callsite)!==key)return;
  this.record={id:sequence++,type:'owner-direct-call',parent:ownerStack[ownerStack.length-1],tick,fn:key,returnAddress:callsite,arguments:Array.from({length:6},(_,i)=>args[i].toString())};events.push(this.record);
 },onLeave(result){if(this.record)this.record.result=result.toString();}
}));}catch(e){unhookedDependencies.push({fn:key,error:String(e)});}}}
hooks.push(Interceptor.attach(base.add(0x102eb00),{onEnter(){tick++;}}));
hooks.push(Interceptor.attach(base.add(0xf62f70),{
 onEnter(args){this.h=args[0];this.id=sequence++;const o=this.h.add(8).readPointer(),v=o.readPointer();addOwner(v.add(0x28).readPointer());
 this.record={id:this.id,type:'death',parent:stack.length?stack[stack.length-1]:null,tick,health:this.h.toString(),owner:o.toString(),before:words(this.h,0x130),methods:{owner_death:address(v.add(0x28).readPointer()),kind:address(v.add(0xa0).readPointer()),extra:address(v.add(0xc8).readPointer())}};
 events.push(this.record);stack.push(this.id);
 },onLeave(){if(stack.pop()!==this.id)throw Error('Death nesting mismatch');this.record.after=words(this.h,0x130);this.record.exit_order=sequence++;}
}));
hooks.push(Interceptor.attach(base.add(0xf63020),{onEnter(args){
 const h=args[0],owner=h.add(8).readPointer(),world=owner.add(8).readPointer(),village=owner.add(0x2c).readS32(),manager=world.add(0x68+village*8).readPointer();
 const list=manager.add(0xb8).readPointer(),n=list.add(12).readS32(),rows=[];
 for(let i=0;i<n;i++){
  const component=list.readPointer().add(i*8).readPointer(),o=component.add(8).readPointer(),character=o.add(0x40).readPointer(),flags=o.add(0x34).readU32();
  if(character.isNull()||(flags&2)===0){rows.push({component:component.toString(),owner:o.toString(),character_active:false});continue;}
  const attack=character.add(0x28).readPointer();rows.push({component:component.toString(),owner:o.toString(),character_active:true,character:character.toString(),attack:attack.toString(),attack_query:attack.isNull()?null:address(attack.readPointer().add(0xc8).readPointer()),fields:[character.add(0x278).readU8(),character.add(0x138).readS32(),character.add(0x468).readS32(),character.add(0x299).readU8()]});
 }
 events.push({id:sequence++,type:'extra-death',parent:stack.length?stack[stack.length-1]:null,tick,health:h.toString(),rows});
}}));
hooks.push(Interceptor.attach(base.add(0xf478c0),{onEnter(args){if(!stack.length)return;this.p=args[0];this.record={id:sequence++,type:'retarget',parent:stack[stack.length-1],tick,character:this.p.toString(),arguments:[args[1].toInt32(),args[2].toInt32(),args[3].toInt32()],before:words(this.p,0x4a0),context:retargetContext(this.p)};events.push(this.record);},onLeave(){if(this.record){this.record.after=words(this.p,0x4a0);this.record.context_after=retargetContext(this.p);}}}));
rpc.exports.finish=function(){for(const h of dependencyHooks)h.detach();for(const h of hooks)h.detach();for(const h of ownerHooks.values())h.detach();if(stack.length||ownerStack.length)throw Error('Incomplete deaths');return {ticks:tick,events,unhookedDependencies};};
'''


def main():
    root=Path('runs/layout-exploration-20261116');out=Path('runs/gpu-engine-implementation-20261117')
    parser=argparse.ArgumentParser();parser.add_argument('--fixture',type=Path,default=root/'feedforward-replay-native-fixture.pt');parser.add_argument('--index',type=int,default=0);parser.add_argument('--owner-details',action='store_true');args=parser.parse_args()
    entry=torch.load(args.fixture,map_location='cpu',weights_only=False)['outcomes'][args.index]
    catalog=json.loads((root/'catalog.json').read_text());record=next(r for r in catalog['eligible'] if r['entry']['id']==entry['layout_id']);scenario,_=task_from_record(record,94000)
    dump=Path('native-engine-research/international-18.647.5/libg-init-memory.bin').read_bytes()
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        env.reset(scenario,attack_options=entry['profile'],army_plan=entry['plan'])
        for a,b in [(0xf62f70,0xf63011),(0xf63020,0xf63127),(0xf478c0,0xf479dd)]:assert env.runtime.mem_read(env.runtime.base+a,b-a)==dump[a:b]
        sites=[];targets={}
        for name in ('f03ec0','f08e40'):
            cfg=json.loads((out/f'cfg-{name}.json').read_text())
            for ins in cfg['instructions']:
                if ins.get('call_target'):
                    address=int(ins['address'],16);target=int(ins['call_target'],16)
                    sites.append([hex(address+ins['size']),hex(target)]);targets[hex(target)]=target
        source=SCRIPT.replace('__OWNER_DETAILS__',json.dumps(args.owner_details)).replace('__OWNER_SITES__',json.dumps(sites)).replace('__OWNER_TARGETS__',json.dumps(list(targets.items())))
        script=env.runtime.session.create_script(source);errors=[];script.on('message',lambda m,data:errors.append(m) if m.get('type')=='error' else None);script.load()
        ready=script.exports_sync.ready()
        assert ready and not errors,(ready,errors)
        if errors:raise AssertionError(errors)
        try:
            for interval in entry['journal']:
                if env.frame['ended']:break
                assert env.frame['step']==interval['step']
                commands=[{k:v for k,v in c.items() if k in ('kind','data','x','y','level','offset')} for c in interval['commands']]
                result=env.advance(interval['ticks'],commands,endpoint_only=True);assert all(c['result']==0 for c in result['commands'])
            outcome=env.stepper.exports_sync.battle_outcome(hex(env.env.level),hex(env.env.mode));assert outcome==entry['outcome'] and env.frame['step']==entry['ticks']
            assert not errors,errors
            trace=script.exports_sync.finish()
        finally:script.unload()
    assert not errors,errors
    assert trace['ticks']==entry['ticks']
    assert all('after' in e for e in trace['events'] if e['type'] in ('death','owner-death','retarget'))
    suffix=f'{args.fixture.stem}-{args.index}'+('-owner-details' if args.owner_details else '')
    with gzip.open(out/f'native-death-trace-{suffix}.json.gz','wt') as f:json.dump(trace,f,separators=(',',':'))
    counts={kind:sum(e['type']==kind for e in trace['events']) for kind in ('death','owner-death','extra-death','retarget','owner-direct-call')}
    report=dict(timestamp=time.time(),passed=True,fixture=str(args.fixture),index=args.index,ticks=trace['ticks'],counts=counts,owner_death_targets=sorted({e['fn'] for e in trace['events'] if e['type']=='owner-death'}),extra_predicate_targets=sorted({e['methods']['extra'] for e in trace['events'] if e['type']=='death'}),retarget_contexts_captured=all('context_after' in e for e in trace['events'] if e['type']=='retarget'),owner_details=args.owner_details,owner_contexts_captured=all('context_after' in e for e in trace['events'] if e['type']=='owner-death') if args.owner_details else False,unhooked_dependencies=trace.get('unhookedDependencies',[]),direct_calls_only=True,terminal_outcome_unchanged=True,scope='Original full-battle entry-only death trace; not a GPU battle.')
    (out/f'native-death-audit-{suffix}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
