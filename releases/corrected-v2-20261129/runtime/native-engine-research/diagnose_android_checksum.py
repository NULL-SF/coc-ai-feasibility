"""Compare original checksum integer inputs without altering native results."""
import argparse
import json
from unicorn import UC_HOOK_CODE
from unicorn.x86_const import UC_X86_REG_RSI,UC_X86_REG_RDX,UC_X86_REG_RDI
from android_native_bridge import AndroidNativeRuntime
from battle_environment import BattleEnvironment
from engine_runtime import OUT,BASE

def main():
    p=argparse.ArgumentParser();p.add_argument('pid',type=int);args=p.parse_args()
    scenario=json.loads((OUT/'matrix/scenarios/baseline.json').read_text())
    android=AndroidNativeRuntime(args.pid)
    native=BattleEnvironment.from_initialized_runtime(scenario,android)
    observer=android.session.create_script('''let entries=[];Interceptor.attach(Process.getModuleByName('libg.so').base.add(0x10631c0),{onEnter(a){entries.push({name:a[1].readUtf8String(),value:a[2].toUInt32(),before:a[0].readU32()});}});rpc.exports={take(){let result=entries;entries=[];return result;}};''')
    observer.load();native.observe();a=observer.exports_sync.take()
    simulated=BattleEnvironment(scenario);b=[]
    def capture(uc,address,size,user):
        ptr=uc.reg_read(UC_X86_REG_RSI);raw=bytes(uc.mem_read(ptr,160)).split(b'\0')[0]
        b.append({'name':raw.decode(),'value':uc.reg_read(UC_X86_REG_RDX)&0xffffffff,'before':int.from_bytes(uc.mem_read(uc.reg_read(UC_X86_REG_RDI),4),'little')})
    simulated.runtime.uc.hook_add(UC_HOOK_CODE,capture,begin=BASE+0x10631c0,end=BASE+0x10631c0)
    simulated.observe()
    differences=[{'index':i,'android':x,'unicorn':y} for i,(x,y) in enumerate(zip(a,b)) if x!=y]
    report={'android':a,'unicorn':b,'differences':differences,'lengths':[len(a),len(b)]}
    (OUT/'android-checksum-diagnosis.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'differences':differences,'lengths':[len(a),len(b)]},indent=2))

if __name__=='__main__':main()
