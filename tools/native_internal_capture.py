"""Independent read-only original CPU movement state snapshot."""
SCRIPT=r'''
const base=Process.getModuleByName('libg.so').base;let entityLevels=[],targetState=[];
rpc.exports={movement(levelString){
 const level=ptr(levelString),rows=[];entityLevels=[];targetState=[];
 for(let village=0;village<2;village++){
  const manager=level.add(0x68+8*village).readPointer();if(manager.isNull())continue;
  for(let kind=0;kind<11;kind++){
  const array=manager.add(kind*8).readPointer();if(array.isNull())continue;
  const count=array.add(12).readS32();if(count<0||count>10000)throw Error('Invalid character count');
  const objects=array.readPointer();
  for(let i=0;i<count;i++){
   const obj=objects.add(i*8).readPointer();if(obj.isNull())continue;
   const hp=obj.add(0x48).readPointer();let team=0;
   if(!hp.isNull()&&hp.readPointer().equals(base.add(0x1862e50)))team=hp.add(0x14).readS32();
   const hpPresent=!hp.isNull()&&hp.readPointer().equals(base.add(0x1862e50));
   const levelPresent=kind===0||kind===1||kind===4;
   entityLevels.push([obj.add(0x30).readS32(),kind,village,levelPresent?1:0,levelPresent?obj.add(kind===0?0x150:0x138).readS32()+1:0,hpPresent?1:0,team]);
   const component=obj.add(0x40).readPointer();let target=[0,0,0,0,0,0];
   if(!component.isNull()&&(obj.add(0x34).readU32()&2)){
    const t=component.add(0x28).readPointer();target=[1,t.isNull()?0:1,t.isNull()?0:t.add(0x30).readS32(),component.add(0x299).readU8(),component.add(0x2a0).readS32(),component.add(0x28f).readU8()];
   }
   targetState.push([obj.add(0x30).readS32(),kind,village,...target]);
   if(kind===1)rows.push([obj.add(0x30).readS32(),village,obj.add(0x138).readS32()+1,team,...[0x224,0x228,0x150,0x154,0x20c,0x160,0x164].map(offset=>obj.add(offset).readS32())]);
  }
 }}
 return rows;
},levels(){return entityLevels;},targets(){return targetState;}};
'''
class NativeInternalCapture:
    def __init__(self,runtime):
        self.agent=runtime.session.create_script(SCRIPT);self.agent.load()
    def movement(self,level):return self.agent.exports_sync.movement(hex(level))
    def levels(self):return self.agent.exports_sync.levels()
    def targets(self):return self.agent.exports_sync.targets()
    def close(self):self.agent.unload()
