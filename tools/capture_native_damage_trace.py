"""Entry-only full-battle damage oracle; original functions remain unmodified.

Records complete health component bytes before/after every damage call, with
nested call ordering and original tick. This is input for migration and first
divergence diagnosis, not evidence that damage already executes on CUDA.
"""
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import torch

from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record

SCRIPT = r'''
const base=Process.getModuleByName('libg.so').base;
const events=[],handles=[];let tick=0,sequence=0,stack=[];
function state(p){return Array.from(new Int32Array(p.readByteArray(0x130)));}
const kindFunctions=new Map();
function kind(p){
 if(p.isNull())return -1;
 const fn=p.readPointer().add(0xa0).readPointer(),key=fn.toString();
 if(!kindFunctions.has(key))kindFunctions.set(key,new NativeFunction(fn,'int',['pointer']));
 return kindFunctions.get(key)(p);
}
function context(hp,source){
 const owner=hp.add(8).readPointer(),world=owner.add(8).readPointer(),flags=owner.add(0x34).readU32();
 const character=owner.add(0x40).readPointer(),manager=owner.add(0xd0).readPointer();
 const characterActive=!character.isNull()&&(flags&2)!==0,ownerKind=kind(owner);
 const effects=[];
 if(!manager.isNull()&&(flags&0x80000)!==0){
  const count=manager.add(0x24).readS32(),array=manager.add(0x18).readPointer();
  for(let i=0;i<count;i++){
   const effect=array.add(i*8).readPointer(),data=effect.add(8).readPointer(),metadata=effect.readPointer();
   const enabled=effect.add(0xb9).readU8(),lo=data.isNull()?0:data.add(0xe0).readS32(),
    hi=data.isNull()?0:data.add(0xe4).readS32(),relevant=enabled!==0&&((lo&0x80000000)!==0||(hi&1)!==0);
   effects.push([enabled,lo,hi,relevant&&!metadata.isNull()?metadata.add(0x74).readS32():0,
    enabled&&(lo&0x80000000)!==0?data.add(0x27c).readS32():0,
    enabled&&(hi&1)!==0?data.add(0x280).readS32():0]);
  }
 }
 const timed=[],list=hp.add(0x68),count=list.add(0xc).readS32();
 for(let i=0;i<count;i++)timed.push([list.readPointer().add(i*4).readS32(),
  list.add(0x10).readPointer().add(i*4).readS32(),list.add(0x20).readPointer().add(i*4).readS32()]);
 return {kind:ownerKind,source_kind:kind(source),world_mode:world.add(0x58).readPointer().readS32(),
  world_damage_disabled:world.add(0x413).readU8(),character_active:characterActive,
  character_timer:characterActive?character.add(0x270).readS32():0,
  character_protection_present:characterActive&&!character.add(0x490).readPointer().isNull(),
  unit_block:ownerKind===1?owner.add(0x13c).readS32():0,effects,timed_effects:timed};
}
handles.push(Interceptor.attach(base.add(0x102eb00),{onEnter(){tick++;}}));
handles.push(Interceptor.attach(base.add(0xf62080),{
 onEnter(args){
  this.target=args[0];this.id=sequence++;
  const record={id:this.id,parent:stack.length?stack[stack.length-1]:null,tick,
   target:this.target.toString(),owner:this.target.add(8).readPointer().toString(),
   amount:args[1].toInt32(),cause:args[2].toInt32(),source:args[3].toString(),
   before:state(this.target),context:context(this.target,args[3]),return_address:this.returnAddress.sub(base).toString()};
  stack.push(this.id);this.record=record;events.push(record);
 },
 onLeave(){
  if(stack.pop()!==this.id)throw Error('Native damage nesting mismatch');
  this.record.after=state(this.target);this.record.exit_order=sequence++;
 }
}));
rpc.exports={finish(){for(const h of handles)h.detach();
 if(stack.length)throw Error('Unfinished native damage call');return {ticks:tick,events};}};
'''


def main():
    root = Path('runs/layout-exploration-20261116')
    out = Path('runs/gpu-engine-implementation-20261117')
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture', type=Path, default=root/'feedforward-replay-native-fixture.pt')
    parser.add_argument('--index', type=int, default=0)
    args = parser.parse_args()
    entry = torch.load(args.fixture, map_location='cpu', weights_only=False)['outcomes'][args.index]
    catalog = json.loads((root/'catalog.json').read_text())
    record = next(r for r in catalog['eligible'] if r['entry']['id'] == entry['layout_id'])
    scenario, _ = task_from_record(record, 94000)
    # Replay the saved account levels verbatim. Recreating a profile with one
    # fixed seed changes higher-level cases and invalidates the comparison.
    profile = entry['profile']
    with HostBionicService() as service, HeadlessBattle(backend='host-bionic', host_service=service, policy_observer=True, reuse_runtime=True) as env:
        env.reset(scenario, attack_options=profile, army_plan=entry['plan'])
        script = env.runtime.session.create_script(SCRIPT)
        script.load()
        try:
            for interval in entry['journal']:
                if env.frame['ended']:
                    break
                assert env.frame['step'] == interval['step']
                commands = [{k: v for k, v in c.items() if k in ('kind', 'data', 'x', 'y', 'level', 'offset')} for c in interval['commands']]
                result = env.advance(interval['ticks'], commands, endpoint_only=True)
                assert all(c['result'] == 0 for c in result['commands'])
            outcome = env.stepper.exports_sync.battle_outcome(hex(env.env.level), hex(env.env.mode))
            assert outcome == entry['outcome'] and env.frame['step'] == entry['ticks'], dict(actual=outcome, expected=entry['outcome'], actual_ticks=env.frame['step'], expected_ticks=entry['ticks'])
            trace = script.exports_sync.finish()
        finally:
            script.unload()
    assert trace['ticks'] == entry['ticks']
    assert all('after' in e and len(e['before']) == len(e['after']) == 76 for e in trace['events'])
    payload = json.dumps(trace, separators=(',', ':')).encode()
    suffix = '' if args.fixture.name == 'feedforward-replay-native-fixture.pt' and args.index == 0 else f'-{args.fixture.stem}-{args.index}'
    with gzip.open(out/f'native-damage-battle-trace{suffix}.json.gz', 'wb') as stream:
        stream.write(payload)
    changed = [e for e in trace['events'] if e['before'] != e['after']]
    hp_changed = [e for e in trace['events'] if e['before'][8] != e['after'][8]]
    report = dict(timestamp=time.time(), passed=True, layout_id=entry['layout_id'], townhall=record['entry']['townhall'], fixture=str(args.fixture), fixture_index=args.index, ticks=trace['ticks'], damage_calls=len(trace['events']),
                  changed_components=len(changed), changed_hp=len(hp_changed),
                  nested_calls=sum(e['parent'] is not None for e in trace['events']),
                  observed_caller_offsets=sorted({e['return_address'] for e in trace['events']}),
                  input_amount_min=min((e['amount'] for e in trace['events']), default=None),
                  input_amount_max=max((e['amount'] for e in trace['events']), default=None),
                  terminal_outcome_unchanged=True, trace_sha256=hashlib.sha256(payload).hexdigest(),
                  gpu_damage_implemented=False, scope='Complete original battle traced at function entries only; complete 0x130 health component bytes captured on entry/exit, no cap. Not a GPU battle result.')
    (out/f'native-damage-battle-audit{suffix}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
