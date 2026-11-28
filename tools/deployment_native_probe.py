"""Read-only queries of the pinned APK's actual deployment predicates."""
SOURCE=r'''
const base=Process.getModuleByName('libg.so').base;
const native=new CModule(`
typedef unsigned char U8;typedef unsigned long long U64;
void query(U8 *level,U64 f1,U64 f2,U64 f3,int *coords,int count,U8 *out){
 void*(*tile)(void*,int,int)=(void*)f1;U8(*subtile)(void*,int,int)=(void*)f2;U8(*place)(void*,int,int)=(void*)f3;
 void *map=*(void**)(level+(*(int*)(level+0x42c))*8);
 for(int i=0;i<count;i++){int x=coords[2*i],y=coords[2*i+1];
 out[i]=map ? (!!tile(map,x>>9,y>>9)) | ((!!subtile(map,x>>8,y>>8))<<1) | ((!!place(map,x>>9,y>>9))<<2) : 0;}
}
`);
const query=new NativeFunction(native.query,'void',['pointer','uint64','uint64','uint64','pointer','int','pointer']);
rpc.exports={inspect(level,coords){
 level=ptr(level);const input=Memory.alloc(coords.length*8),out=Memory.alloc(coords.length);
 coords.forEach((p,i)=>{input.add(i*8).writeS32(p[0]);input.add(i*8+4).writeS32(p[1]);});
 query(level,uint64(base.add(0xfc72c0).toString()),uint64(base.add(0xfc7670).toString()),uint64(base.add(0xfc72f0).toString()),input,coords.length,out);
 const map=level.add(level.add(0x42c).readS32()*8).readPointer();const cache=map.add(0x28).readPointer();
 return {raw_bounds:[level.add(0x18).readS32(),level.add(0x1c).readS32()],village:level.add(0x42c).readS32(),
 map_size:[map.readS32(),map.add(4).readS32()],cached:!cache.isNull(),clock:level.add(0x60).readS32(),bits:Array.from(new Uint8Array(out.readByteArray(coords.length)))};
}};
'''
def inspect(runtime,level,coords):
 script=runtime.session.create_script(SOURCE);script.load()
 try:return script.exports_sync.inspect(hex(level),coords)
 finally:script.unload()
