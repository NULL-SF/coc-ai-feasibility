"""Read-only original command queue/result hooks, independent of rendering."""
COMMANDS = r'''
const b=Process.getModuleByName('libg.so').base;let level=ptr('__LEVEL__'),results=[],queued=new Map();
const commandKinds={7885:'troop',7739:'spell',7641:'hero',7060:'ability',7853:'reinforcement',7183:'unload',7654:'recall',7398:'hero_mode'};
Interceptor.attach(b.add(0xe06550),{onEnter(a){
 const p=a[1].readPointer();if(p.isNull())return;
 const type=new NativeFunction(p.readPointer().add(0x20).readPointer(),'int',['pointer'])(p);
 const item={command_type:type,kind:commandKinds[type]||'native'};
 if(commandKinds[type]&&type!==7654){
  const data=p.add(0x10).readPointer();if(!data.isNull())item.data=data.add(24).readS32();
  if([7885,7739,7641,7853].includes(type)){item.x=p.add(0x18).readS32()/512;item.y=p.add(0x1c).readS32()/512;}
  if(type===7398)item.mode=p.add(0x18).readS32();
  if(type===7885&&p.add(0x20).readU8()){item.kind='siege';item.source='donated';item.slot=p.add(0x24).readS32();}
  if(type===7739&&p.add(0x20).readU8()){item.source='donated';item.donated_level=p.add(0x24).readS32();}
 }
 queued.set(p.toString(),item);
}});
Interceptor.attach(b.add(0xe06d9e),{onEnter(){const pointer=this.context.r13.toString();results.push({...queued.get(pointer),pointer,result:this.context.rax.toInt32(),clock:level.add(0x60).readS32()});queued.delete(pointer);}});
rpc.exports={resetCommands(address){level=ptr(address);results=[];queued.clear();},pendingCommandCount(){return queued.size;},take(){let out=results;results=[];return out;}};
'''
