"""Read-only original RNG calls, ordered by their actual completion."""
SCRIPT=r'''
const base=Process.getModuleByName('libg.so').base;let rows=[];
for(const [offset,kind] of [[0x113c7c0,0],[0x113c700,1],[0x113c7a0,2],[0x113c710,3],[0x113c760,4]]){
 Interceptor.attach(base.add(offset),{
  onEnter(args){this.state=args[0];this.before=kind===0?args[0].readU32():((kind===3||kind===4)?args[1].toUInt32():0);this.bound=kind===0?args[1].toUInt32():0;this.caller=this.returnAddress.sub(base).toUInt32();},
  onLeave(value){rows.push([kind,this.before,this.bound,kind===0?value.toUInt32():0,this.state.readU32(),this.caller]);}
 });
}
Interceptor.attach(base.add(0xe06d9e),{onEnter(){rows.push([5,this.context.rax.toUInt32(),ptr('__LEVEL__').add(0x60).readU32(),0,0,0]);}});
rpc.exports={take(){const result=rows;rows=[];return result;}};
'''
class NativeRngCapture:
    def __init__(self,runtime,level):
        self.agent=runtime.session.create_script(SCRIPT.replace('__LEVEL__',hex(level)));self.agent.load()
    def take(self):return self.agent.exports_sync.take()
    def close(self):self.agent.unload()
