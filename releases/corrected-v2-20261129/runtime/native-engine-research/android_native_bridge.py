"""Call unmodified libg entry points in an Android/Bionic component process."""
import struct
import os
import time
import frida

SCRIPT=r'''
const module=Process.getModuleByName('libg.so');
const libc=Process.getModuleByName('libc.so');
const calloc=new NativeFunction(libc.getExportByName('calloc'),'pointer',['size_t','size_t']);
const functions=new Map();
rpc.exports={
 info(){return {base:module.base.toString(),size:module.size,process:Process.id,arch:Process.arch,unix_seconds:Math.floor(Date.now()/1000)};},
 alloc(size){return calloc(1,size).toString();},
 read(address,size){return ptr(address).readByteArray(size);},
 write(address,data){ptr(address).writeByteArray(data);},
 observe(level,mode,attacker,inventory,step){
  level=ptr(level);mode=ptr(mode);attacker=ptr(attacker);let entities=[];
  for(let village=0;village<2;village++){
   let manager=level.add(0x68+village*8).readPointer();if(manager.isNull())continue;
   for(let kind=0;kind<11;kind++){
    let array=manager.add(kind*8).readPointer();if(array.isNull())continue;
    let count=array.add(12).readS32();if(count<0||count>10000)throw Error('Invalid object count');let pointers=array.readPointer();
    for(let i=0;i<count;i++){
     let obj=pointers.add(i*8).readPointer();if(obj.isNull())continue;let data=obj.add(24).readPointer();
     let size=data.add(12).readU32();let name=(size>=8?data.add(16).readPointer():data.add(16)).readUtf8String(size);
     let entity={id:obj.add(0x30).readS32(),kind,village,data:data.add(24).readS32(),name,x_raw:obj.add(0x20).readS32(),y_raw:obj.add(0x24).readS32()};
     let hp=obj.add(0x48).readPointer();if(!hp.isNull()&&hp.readPointer().equals(module.base.add(0x1862e50))){entity.hp_raw=hp.add(0x20).readS32();entity.max_hp_raw=hp.add(0x1c).readS32();entity.hp_component_active=!!(obj.add(0x34).readS32()&4);}entities.push(entity);
    }
   }
  }
  const call=(off,args)=>Number(rpc.exports.call(off,args.map(String)))>>>0;
  let log=level.add(0x40).readPointer();return {step,clock:level.add(0x60).readS32(),native_checksum:call(0x1031c60,[mode,0,1,1]),destruction:log.add(0x1d0).readS32(),ended:!!log.add(0x1ba).readU8(),entities,inventory:inventory.map(x=>({data:x.data,count:call(0xd521b0,[attacker,x.pointer]),level:call(0xd53db0,[attacker,x.pointer])+1}))};
 },
 call(offset,args){let key=offset+':'+args.length;let fn=functions.get(key);if(!fn){fn=new NativeFunction(module.base.add(offset),'uint64',args.map(()=> 'uint64'),{exceptions:'steal'});functions.set(key,fn);}try{return fn(...args.map(x=>uint64(x))).toString();}catch(e){let context=e.context;let detail=context?JSON.stringify(context)+' trace '+Thread.backtrace(context,Backtracer.ACCURATE).map(a=>DebugSymbol.fromAddress(a).toString()).join(' | '):'';throw new Error(e.toString()+' native context '+detail);}}
};
'''

def attach_when_ready(device,pid):
    # Initializer detachment may still be unloading the same native agent.
    delays=(.05,.1,.2,.4,.8)
    for attempt in range(len(delays)+1):
        try:return device.attach(pid)
        except frida.ProtocolError as exc:
            transient=str(exc).lower()
            if not any(message in transient for message in ('agent is unloading','connection is closed')) or attempt==len(delays):raise
            time.sleep(delays[attempt])

class AndroidNativeRuntime:
    def __init__(self,pid,*,address=None):
        self.device=frida.get_device_manager().add_remote_device(address or os.environ.get('COC_FRIDA_ADDRESS','127.0.0.1:27043'))
        self.session=attach_when_ready(self.device,pid)
        self.script=self.session.create_script(SCRIPT)
        self.script.load();self.rpc=self.script.exports_sync
        self.info=self.rpc.info();self.base=int(self.info['base'],16)
        self.uc=self
        self.events=[]
    def alloc(self,size):return int(self.rpc.alloc(size),16)
    def mem_read(self,address,size):return self.rpc.read(hex(address),size)
    def mem_write(self,address,data):self.rpc.write(hex(address),bytes(data))
    def read64(self,address):return struct.unpack('<Q',self.mem_read(address,8))[0]
    def write64(self,address,value):self.mem_write(address,struct.pack('<Q',value))
    def call(self,offset,*args,**limits):
        try:return int(self.rpc.call(offset,[str(x&0xffffffffffffffff) for x in args]))
        except Exception as exc:raise RuntimeError(f'Native entry {offset:#x}: {exc}') from exc
    def put(self,data):
        p=self.alloc(len(data));self.mem_write(p,data);return p
    def string(self,text):
        p=self.alloc(16);self.call(0x12c70e0,p,self.put(text.encode()+b'\0'));return p
    def string_value(self,p):
        size=struct.unpack('<I',self.mem_read(p+4,4))[0];data=self.read64(p+8) if size>=8 else p+8;return self.mem_read(data,size)
    def parse_json(self,value):
        import json
        return self.call(0x113bc10,self.string(json.dumps(value,separators=(',',':'))),0,100)
