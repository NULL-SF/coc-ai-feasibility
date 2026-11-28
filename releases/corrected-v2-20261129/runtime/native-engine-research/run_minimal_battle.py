"""Execute original queued deployment and battle ticks; export observed state."""
import argparse, hashlib, json, struct, time
from engine_runtime import EngineRuntime, OUT, BASE
from unicorn import UC_HOOK_CODE
from unicorn.x86_const import UC_X86_REG_RAX, UC_X86_REG_R13, UC_X86_REG_RIP

def run(deploy=20, label='minimal-battle'):
 r=EngineRuntime(); s=r.restore(OUT/'first-battle-checkpoint'); mode=s['mode']; level=r.read64(mode+16)
 report={'completed_battle':False,'commands':[],'frames':[],'source':'original libg 18.647.5, custom scenario','deployment_count':deploy}
 def u32(p): return struct.unpack('<I',r.uc.mem_read(p,4))[0]
 def frame(t):
  entities=[]
  for village in range(2):
   world=r.read64(level+0x68+village*8)
   if not world: continue
   manager=world
   for kind in range(11):
    arr=r.read64(manager+kind*8)
    if not arr: continue
    count=u32(arr+12)
    if count>10000: raise ValueError(('array count',hex(arr),count))
    data=r.read64(arr)
    for i in range(count):
     obj=r.read64(data+i*8)
     if not obj: continue
     d=r.read64(obj+24)
     entities.append({'id':u32(obj+0x30),'kind':kind,'village':village,'name':r.string_value(d+8).decode(),'data':u32(d+24),'x':u32(obj+32)/512,'y':u32(obj+36)/512})
  log=r.read64(level+0x40)
  return {'step':t,'clock':u32(level+0x60),'destruction':u32(log+0x1d0),'ended':bool(r.uc.mem_read(log+0x1ba,1)[0]),'entities':entities}
 def executed(uc,a,size,user):
  result=uc.reg_read(UC_X86_REG_RAX)&0xffffffff
  report['commands'].append({'result':result if result<2**31 else result-2**32,'clock':u32(level+0x60)})
 r.uc.hook_add(UC_HOOK_CODE,executed,begin=BASE+0xe06d9e,end=BASE+0xe06d9e)
 started=time.monotonic()
 try:
  report['frames'].append(frame(0))
  for step in range(20000):
   if step<deploy*4 and step%4==0:
    slot=r.alloc(8);r.call(0xe02c60,slot,7885);cmd=r.read64(slot)
    value={'base':{'t':u32(level+0x60)},'d':4000000,'x':16*512,'y':21*512,'a':False,'s':0}
    r.call(0xe124b0,cmd,r.parse_json(value))
    r.call(0xe06550,r.read64(mode+24),slot)
   ended=r.call(0x102eb00,mode)
   if step%32==0 or ended: report['frames'].append(frame(step+1))
   if ended:
    report['completed_battle']=True;report['end_step']=step+1;break
  report['army_remaining']=r.call(0xd521b0,r.read64(level+0x50),s['barbarian'])
  report['final_destruction']=report['frames'][-1]['destruction']
  report['trace_sha256']=hashlib.sha256(json.dumps(report['frames'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
 except Exception as exc:
  import traceback; traceback.print_exc(); report['error']=str(exc);report['error_pc']=hex(r.uc.reg_read(UC_X86_REG_RIP))
 report['elapsed_seconds']=time.monotonic()-started;report['events']=r.events[-12:]
 (OUT/(label+'.json')).write_text(json.dumps(report,indent=2))
 print(json.dumps({k:v for k,v in report.items() if k!='frames'},indent=2))
 print('first frame',report['frames'][:1])
 return report
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--deploy',type=int,default=20);parser.add_argument('--label',default='minimal-battle')
 args=parser.parse_args()
 if not 0<=args.deploy<=20: parser.error('deployment count must be 0..20')
 run(args.deploy,args.label)
