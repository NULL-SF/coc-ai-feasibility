"""Observe real JNI lookups in isolated SDK probes; never replace return values."""
SOURCE = r'''
const events=[];
const attach=new NativeFunction(Process.getModuleByName('liboffline_art_host.so').getExportByName('attach_component_thread'),'int',[]);
attach();
const getVMs=new NativeFunction(Process.getModuleByName('libart.so').getExportByName('JNI_GetCreatedJavaVMs'),'int',['pointer','int','pointer']);
const vms=Memory.alloc(Process.pointerSize), count=Memory.alloc(4);
if(getVMs(vms,1,count)!==0||count.readS32()<1)throw Error('No actual ART VM');
const vm=vms.readPointer(),envOut=Memory.alloc(Process.pointerSize);
const getEnv=new NativeFunction(vm.readPointer().add(6*Process.pointerSize).readPointer(),'int',['pointer','pointer','int']);
if(getEnv(vm,envOut,0x10006)!==0)throw Error('No actual JNI environment');
const env=envOut.readPointer(),table=env.readPointer();
function string(p){try{return p.isNull()?null:p.readUtf8String();}catch(e){return '<unreadable>';}}
for(const [index,name,ni,si] of [[6,'FindClass',1,-1],[33,'GetMethodID',2,3],[113,'GetStaticMethodID',2,3],[94,'GetFieldID',2,3],[144,'GetStaticFieldID',2,3]]){
 Interceptor.attach(table.add(index*Process.pointerSize).readPointer(),{
  onEnter(args){this.event={name,thread:Process.getCurrentThreadId(),class:ni===1?null:args[1].toString(),member:string(args[ni]),signature:si<0?null:string(args[si])};events.push(this.event);},
  onLeave(value){this.event.result=value.toString();}
 });
}
for(const [index,name] of [[28,'NewObject'],[29,'NewObjectV'],[30,'NewObjectA'],[34,'CallObjectMethod'],[35,'CallObjectMethodV'],[36,'CallObjectMethodA'],[114,'CallStaticObjectMethod'],[115,'CallStaticObjectMethodV'],[116,'CallStaticObjectMethodA'],[21,'NewGlobalRef'],[232,'GetObjectRefType'],[27,'AllocObject'],[31,'GetObjectClass'],[32,'IsInstanceOf']]){
 Interceptor.attach(table.add(index*Process.pointerSize).readPointer(),{
  onEnter(args){this.event={name,thread:Process.getCurrentThreadId(),object:args[1].toString(),method:args[2].toString(),arg:args[3].toString()};if(events.length<3000)events.push(this.event);
   if([29,30,35,36,115,116].includes(index))try{this.event.argument_bytes=Array.from(new Uint8Array(args[3].readByteArray(64)));}catch(e){}
  },onLeave(value){this.event.result=value.toString();}
 });
}
rpc.exports={take(){return events;},info(){return {env:env.toString(),vm:vm.toString()};}};
'''


def attach(runtime):
    script = runtime.session.create_script(SOURCE)
    script.load()
    return script
