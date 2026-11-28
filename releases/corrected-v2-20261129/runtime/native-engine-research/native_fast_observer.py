"""Read-only native snapshot copy, preserving the historical observer schema.

This copies the exact same fields as android_native_bridge.SCRIPT.observe into
a private packed buffer. It implements no game logic and invokes the same
original checksum/inventory getters. Names are immutable pinned data records.
"""
SOURCE = r'''
const snapshotModule=new CModule(`
typedef unsigned long long U64;
typedef unsigned int U32;
typedef unsigned char U8;
typedef struct {U64 data_pointer; int id,kind,village,data,x,y,hp,max_hp,hp_active,hp_present;} Record;
int record_size(void){return sizeof(Record);}
// Invoke the same original read-only functions with the same arguments/order,
// avoiding an ART attachment and JS/native transition for every inventory item.
void header(U8 *level, void *mode, void *attacker, U32 step, U32 count,
            U32 inv_count, U64 *data_pointers, U32 *data_ids,
            U64 checksum_address, U64 count_address, U64 level_address, U32 *out) {
 U32 (*checksum)(void*,U64,U64,U64)=(void*)checksum_address;
 U32 (*get_count)(void*,void*)=(void*)count_address;
 U32 (*get_level)(void*,void*)=(void*)level_address;
 U8 *log=*(U8**)(level+0x40);
 out[0]=0x31434f43;out[1]=step;out[2]=*(U32*)(level+0x60);
 out[3]=checksum(mode,0,1,1);out[4]=*(U32*)(log+0x1d0);
 out[5]=!!*(U8*)(log+0x1ba);out[6]=count;out[7]=inv_count;
 for(U32 i=0;i<inv_count;i++) {
  out[8+i*3]=data_ids[i];
  out[9+i*3]=get_count(attacker,(void*)data_pointers[i]);
  out[10+i*3]=get_level(attacker,(void*)data_pointers[i])+1;
 }
}
int collect(U8 *level, Record *out, int capacity, U64 hp_vtable){
 int n=0;
 for(int village=0;village<2;village++){
  U8 *manager=*(U8**)(level+0x68+village*8);
  if(!manager)continue;
  for(int kind=0;kind<11;kind++){
   U8 *array=*(U8**)(manager+kind*8);
   if(!array)continue;
   int count=*(int*)(array+12);
   if(count<0||count>10000)return -1;
   U8 **objects=*(U8***)(array);
   for(int i=0;i<count;i++){
    U8 *obj=objects[i];if(!obj)continue;
    if(n>=capacity)return -2;
    U8 *data=*(U8**)(obj+24);Record *r=out+n++;
    r->data_pointer=(U64)data;r->id=*(int*)(obj+0x30);
    r->kind=kind;r->village=village;r->data=*(int*)(data+24);
    r->x=*(int*)(obj+0x20);r->y=*(int*)(obj+0x24);
    U8 *hp=*(U8**)(obj+0x48);r->hp_present=0;
    r->hp=0;r->max_hp=0;r->hp_active=0;
    if(hp&&*(U64*)hp==hp_vtable){
     r->hp_present=1;r->hp=*(int*)(hp+0x20);r->max_hp=*(int*)(hp+0x1c);
     r->hp_active=!!(*(int*)(obj+0x34)&4);
    }
   }
  }
 }
 return n;
}
`);
const snapshotSize=new NativeFunction(snapshotModule.record_size,'int',[])();
if(snapshotSize!==48)throw Error('Unexpected native snapshot ABI: '+snapshotSize);
const collectSnapshot=new NativeFunction(snapshotModule.collect,'int',['pointer','pointer','int','uint64'],{exceptions:'steal'});
const snapshotHeader=new NativeFunction(snapshotModule.header,'void',['pointer','pointer','pointer','uint32','uint32','uint32','pointer','pointer','uint64','uint64','uint64','pointer'],{exceptions:'steal'});
const snapshotCapacity=12000,snapshotBuffer=Memory.alloc(snapshotCapacity*48),snapshotNames=new Map();
const headerBuffer=Memory.alloc(32+1000*12),inventoryPointers=Memory.alloc(1000*8),inventoryIds=Memory.alloc(1000*4);
let packedInventoryKey=null;
// Binary transport contains every historical field, at every original tick.
// Keep immutable names outside the repeated entity payload; the host resolves
// previously unseen data pointers once through names(), without guessing IDs.
function packedSnapshot(level,mode,attacker,inventory,step){
 level=ptr(level);mode=ptr(mode);attacker=ptr(attacker);
 const count=collectSnapshot(level,snapshotBuffer,snapshotCapacity,uint64(m.base.add(0x1862e50).toString()));
 if(count<0)throw Error('Native snapshot bounds: '+count);
 if(inventory.length>1000)throw Error('Native inventory bounds');
 const key=inventory.map(x=>x.data+':'+x.pointer).join(',');
 if(key!==packedInventoryKey){inventory.forEach((x,i)=>{inventoryPointers.add(i*8).writePointer(ptr(x.pointer));inventoryIds.add(i*4).writeU32(x.data);});packedInventoryKey=key;}
 snapshotHeader(level,mode,attacker,step,count,inventory.length,inventoryPointers,inventoryIds,
  uint64(m.base.add(0x1031c60).toString()),uint64(m.base.add(0xd521b0).toString()),uint64(m.base.add(0xd53db0).toString()),headerBuffer);
 return [headerBuffer.readByteArray(32+inventory.length*12),snapshotBuffer.readByteArray(count*48)];
}
function snapshotDataNames(addresses){return addresses.map(address=>{const p=ptr(address),n=p.add(12).readU32();if(n>1000)throw Error('Invalid native data name length');return (n>=8?p.add(16).readPointer():p.add(16)).readUtf8String(n);});}
api.slowObserve=api.observe;
api.observe=function(level,mode,attacker,inventory,step){
 level=ptr(level);mode=ptr(mode);attacker=ptr(attacker);
 const count=collectSnapshot(level,snapshotBuffer,snapshotCapacity,uint64(m.base.add(0x1862e50).toString()));
 if(count<0)throw Error('Native snapshot bounds: '+count);
 const bytes=new DataView(snapshotBuffer.readByteArray(count*48)),entities=[];
 for(let i=0;i<count;i++){
  const off=i*48,data=bytes.getInt32(off+20,true);
  let name=snapshotNames.get(data);
  if(name===undefined){const p=snapshotBuffer.add(off).readPointer(),n=p.add(12).readU32();if(n>1000)throw Error('Invalid native data name length');name=(n>=8?p.add(16).readPointer():p.add(16)).readUtf8String(n);snapshotNames.set(data,name);}
  const e={id:bytes.getInt32(off+8,true),kind:bytes.getInt32(off+12,true),village:bytes.getInt32(off+16,true),data,name,x_raw:bytes.getInt32(off+24,true),y_raw:bytes.getInt32(off+28,true)};
  if(bytes.getInt32(off+44,true)){e.hp_raw=bytes.getInt32(off+32,true);e.max_hp_raw=bytes.getInt32(off+36,true);e.hp_component_active=!!bytes.getInt32(off+40,true);}
  entities.push(e);
 }
 const call=(off,args)=>Number(api.call(off,args.map(String)))>>>0;
 const log=level.add(0x40).readPointer();
 return {step,clock:level.add(0x60).readS32(),native_checksum:call(0x1031c60,[mode,0,1,1]),destruction:log.add(0x1d0).readS32(),ended:!!log.add(0x1ba).readU8(),entities,inventory:inventory.map(x=>({data:x.data,count:call(0xd521b0,[attacker,x.pointer]),level:call(0xd53db0,[attacker,x.pointer])+1}))};
};
'''
