"""Track original C++ allocations during tick-zero world construction.

Install after native resource initialization and before scenario construction.
Only actual allocator returns establish ownership; readable mappings alone do
not. Existing static-resource allocations remain explicitly untracked.
"""
SCRIPT=r'''
const base=Process.getModuleByName('libg.so').base,live=new Map();
let allocations=0,deletions=0;
for(const offset of [0x17ce6f0,0x17ce870,0x17ce9a0])Interceptor.attach(base.add(offset),{
 onEnter(args){this.size=args[0].toString();},
 onLeave(result){if(!result.isNull()){live.set(result.toString(),this.size);allocations++;}}
});
for(const offset of [0x17ce6d0,0x17ce840])Interceptor.attach(base.add(offset),{
 onEnter(args){if(!args[0].isNull()){live.delete(args[0].toString());deletions++;}}
});
rpc.exports={snapshot(){return {records:Array.from(live.entries()),allocations,deletions,scope:'Original C++ new/new[]/nothrow-new PLT calls since scenario construction; static preexisting resource ownership is not inferred.'};}};
'''

class NativeAllocationCapture:
    def __init__(self,runtime):
        self.agent=runtime.session.create_script(SCRIPT);self.agent.load()
    def snapshot(self):
        value=self.agent.exports_sync.snapshot()
        value['records']=[(int(pointer,16),int(size,16) if size.startswith('0x') else int(size)) for pointer,size in value['records']]
        return value
    def close(self):self.agent.unload()
