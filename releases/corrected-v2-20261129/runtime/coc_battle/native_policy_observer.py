"""Pinned read-only decision observations; historical per-tick ABI stays unchanged."""
SOURCE = r'''
const pb=Process.getModuleByName('libg.so').base;
let policyRevealed=new Set(),policyAbilities=new Map(),policyTriggered=new Set(),policyTrapMemory=new Map();
function policyKey(o){return o.add(0x30).readS32()+':'+o.add(0x18).readPointer().add(24).readS32();}
Interceptor.attach(pb.add(0xf75af0),{onEnter(a){this.c=a[0];this.before=!!this.c.add(0x28).readU8();},onLeave(){if(!this.before&&this.c.add(0x28).readU8()){const o=this.c.add(8).readPointer();policyRevealed.add(policyKey(o));const id=o.add(24).readPointer().add(24).readS32();if(id>=12000000&&id<13000000){const key=policyKey(o);policyTriggered.add(key);policyTrapMemory.set(key,{id:o.add(0x30).readS32(),data:id,kind:4,village:0,x_raw:o.add(0x20).readS32(),y_raw:o.add(0x24).readS32(),level:o.add(0x138).readS32()+1,revealed:true,trap_triggered:true,runtime_present:false,trap_spent:true,runtime_effects:[]});}}}});
// A hidden defense firing has become observable; never expose it from layout alone.
Interceptor.attach(pb.add(0xf4cbb0),{onEnter(a){policyRevealed.add(policyKey(a[0].add(8).readPointer()));}});
Interceptor.attach(pb.add(0xe2b410),{onEnter(a){this.o=a[0];},onLeave(v){if(v.toInt32())policyAbilities.set(policyKey(this.o),true);}});
const policyMaskModule=new CModule(`
typedef unsigned char U8; typedef unsigned long long U64;
void mask(U8 *level,U64 f1,U64 f2,U64 f3,int subdivisions,U8 *out){
 void*(*tile)(void*,int,int)=(void*)f1;
 U8(*subtile)(void*,int,int)=(void*)f2;
 U8(*place)(void*,int,int)=(void*)f3;
 void *map=*(void**)(level+(*(int*)(level+0x42c))*8);
 int n=50*subdivisions;
 for(int y=0;y<n;y++)for(int x=0;x<n;x++){
 int rx=(2*x+1)*256/subdivisions,ry=(2*y+1)*256/subdivisions;
 out[y*n+x]=map&&tile(map,rx>>9,ry>>9)&&subtile(map,rx>>8,ry>>8)&&place(map,rx>>9,ry>>9);
 }
}
`);
const policyMask=new NativeFunction(policyMaskModule.mask,'void',['pointer','uint64','uint64','uint64','int','pointer']);
const policyMaskBuffer=Memory.alloc(2500);
const policyHalfMaskBuffer=Memory.alloc(10000);
const policyHeroReady=new NativeFunction(pb.add(0xf0e980),'bool',['pointer']);
const policyIsHero=new NativeFunction(pb.add(0xf112c0),'bool',['pointer']);
const policyHealth=new NativeFunction(pb.add(0xf0f350),'pointer',['pointer']);
const policyAbilityComponent=new NativeFunction(pb.add(0xf0f390),'pointer',['pointer']);
const policyChargedAbilities=new NativeFunction(pb.add(0xf73ed0),'bool',['pointer']);
const policyFirstAbility=new NativeFunction(pb.add(0xf73480),'pointer',['pointer','int']);
const policyNextAbility=new NativeFunction(pb.add(0xf73540),'pointer',['pointer','int']);
const policyAbilityFlag=new NativeFunction(pb.add(0xf733e0),'bool',['pointer','int']);
const policyMovement=new NativeFunction(pb.add(0xf0f6b0),'pointer',['pointer']);
const policyMovementState=new NativeFunction(pb.add(0xf44a90),'pointer',['pointer','int']);
// Read-only mirror of all preconditions before e2b410/f0c320 mutate state.
// In particular, charged alone does not imply activation is possible this tick.
function policyCanActivate(o){
 if(!policyIsHero(o)||!policyHeroReady(o)||o.add(0x17f).readU8()||
    (o.add(0x184).readU8()&&!o.add(0x185).readU8()))return false;
 const hp=policyHealth(o);if(hp.isNull()||hp.add(0x14).readS32()!==0)return false;
 if(o.add(0x13c).readS32()>0||o.add(0x140).readS32()>0){
  const level=o.add(8).readPointer(),call=(off,...args)=>api.call(off,args.map(String));
  let avatar=ptr(call(0xd79c80,level.add(0x48).readPointer()));
  if(avatar.isNull())avatar=ptr(call(0xf96c10,level));
  if(avatar.isNull())return false;
  const replacement=ptr(call(0xd54790,avatar,o.add(0x18).readPointer(),Number(!Number(call(0xf997d0,level)))));
  if(replacement.isNull()||!replacement.add(0x460).readU8())return false;
  const manager=level.add(0x68+8*level.add(0x420).readS32()).readPointer(),array=manager.add(8).readPointer();
  for(let i=0;i<array.add(12).readS32();i++){
   const unit=array.readPointer().add(8*i).readPointer();
   if(!unit.add(0x18).readPointer().equals(replacement))continue;
   const h=policyHealth(unit);if(h.isNull()||h.add(0x14).readS32()!==0)continue;
   return !unit.add(0x184).readU8()||!!unit.add(0x185).readU8();
  }
  return false;
 }
 const component=policyAbilityComponent(o);if(component.isNull())return false;
 let ability=policyFirstAbility(component,1);if(ability.isNull())ability=policyNextAbility(component,1);
 if(ability.isNull())return false;
 const movement=policyMovement(o);
 if(policyAbilityFlag(component,0x2a)&&(movement.isNull()||policyMovementState(movement,0).isNull())&&o.add(0x12c).readS32()<128)return false;
 if(ability.add(0xf4).readS32()!==0){
  const definition=ability.readPointer(),level=ability.add(0x48).readS32();
  const duration=definition.add(0x298).readPointer().add(4*level).readS32();
  const remaining=Math.max(0,duration-ability.add(0xd0).readS32()+ability.add(0xe4).readS32());
  if(remaining>=67)return false;
 }
 return !!policyChargedAbilities(component);
}
rpc.exports={...rpc.exports,
 heroModes(attacker,heroes){
  const avatar=ptr(attacker);
  return heroes.map(id=>{const data=ptr(api.call(0xe875b0,[String(id),'27','-1']));
   return {id,cnt:Number(api.call(0xd54770,[avatar.toString(),data.toString()]))};});
 },
 policyControls(level,attacker){
  level=ptr(level);const abilities=[];
  for(let village=0;village<2;village++){
   const manager=level.add(0x68+8*village).readPointer();if(manager.isNull())continue;
   const a=manager.add(8).readPointer();if(a.isNull())continue;
   const n=a.add(12).readS32();if(n<0||n>12000)throw Error('Control entity bounds');
   for(let i=0;i<n;i++){
    const o=a.readPointer().add(i*8).readPointer();if(o.isNull())continue;
    const data=o.add(24).readPointer().add(24).readS32();if(data<28000000||data>=29000000)continue;
    const hp=o.add(0x48).readPointer();
    if(hp.isNull()||!hp.readPointer().equals(pb.add(0x1862e50))||hp.add(0x14).readS32()!==0||hp.add(0x20).readS32()<=0)continue;
    abilities.push({data,ready:policyCanActivate(o),may_become_ready:!o.add(0x184).readU8()||!!o.add(0x185).readU8()});
   }
  }
  const avatar=ptr(attacker),a=avatar.add(0x1d0).readPointer();let stock=0,reinforcementReady=false;
  if(!a.isNull()){
   const n=a.add(12).readS32();if(n<0||n>1000)throw Error('Control donation bounds');
   for(let i=0;i<n;i++){const row=a.readPointer().add(i*8).readPointer();if(!row.isNull())stock+=Math.max(0,row.add(12).readS32());}
  }
  if(stock){
   const call=(off,...args)=>api.call(off,args.map(String));
   const castle=ptr(call(0xe875b0,16000000,15,-1)),manager=level.add(0x68).readPointer();
   reinforcementReady=!castle.isNull()&&Number(call(0xf19b30,manager,castle,-1))<=0&&
    Number(call(0xd55660,avatar))>0&&Number(call(0xd55640,avatar))>0&&!ptr(call(0xd54cd0,avatar)).isNull();
  }
  return {abilities,donation_stock:stock,reinforcement_ready:reinforcementReady,revealed:Array.from(policyRevealed)};
 },
 battleOutcome(level,mode){
  level=ptr(level);const log=level.add(0x40).readPointer();
  const timer=ptr(mode).add(0x48).readPointer();
  const remaining=timer.isNull()?null:Number(api.call(0x105c410,[timer.toString(),level.add(0x60).toString()]));
  const stars=Number(api.call(0xd87540,[log.toString()]));
  return {stars,destruction:log.add(0x1d0).readS32(),
   ended:!!log.add(0x1ba).readU8(),remaining_native:remaining,
   source:'native-stars-d87540-damage-1d0-timer-105c410'};
 },
 resetPolicy(){policyRevealed.clear();policyAbilities.clear();policyTriggered.clear();policyTrapMemory.clear();},
 policyState(level,attacker,subdivisions=1,mode=null){
  if(subdivisions!==1&&subdivisions!==2)throw Error("Invalid position subdivisions");
  level=ptr(level);let entities=[];
  for(let village=0;village<2;village++){
   const manager=level.add(0x68+8*village).readPointer();if(manager.isNull())continue;
   for(let kind=0;kind<11;kind++){
    const a=manager.add(8*kind).readPointer();if(a.isNull())continue;
    const n=a.add(12).readS32();if(n<0||n>12000)throw Error('Policy entity bounds');
    for(let i=0;i<n;i++){
     const o=a.readPointer().add(8*i).readPointer();if(o.isNull())continue;
     const data=o.add(24).readPointer(),key=policyKey(o),hp=o.add(0x48).readPointer();
     let row={id:o.add(0x30).readS32(),data:data.add(24).readS32(),kind,village,
      x_raw:o.add(0x20).readS32(),y_raw:o.add(0x24).readS32(),revealed:policyRevealed.has(key)};
     if(!hp.isNull()&&hp.readPointer().equals(pb.add(0x1862e50))){
      row.team=hp.add(0x14).readS32();row.hp_raw=hp.add(0x20).readS32();row.max_hp_raw=hp.add(0x1c).readS32();
     }
     if(kind===0)row.level=o.add(0x150).readS32()+1;
     if(kind===1||kind===4)row.level=o.add(0x138).readS32()+1;
     if(kind===1&&row.data>=28000000&&row.data<29000000&&row.team===0){
      row.is_clone=!!o.add(0x17f).readU8();
      row.ability_ready=policyCanActivate(o);
      row.ability_may_become_ready=!o.add(0x184).readU8()||!!o.add(0x185).readU8();
      row.ability_used=policyAbilities.has(key);
     }
     runtimeProperties(o,row);
     entities.push(row);
    }
   }
  }
  const liveKeys=new Set(entities.map(e=>e.id+":"+e.data));
  for(const [key,memory] of policyTrapMemory)if(!liveKeys.has(key))entities.push(memory);
  const donations=[];
  const castleData=ptr(api.call(0xe875b0,['16000000','15','-1']));
  const avatar=ptr(attacker),manager=level.add(0x68).readPointer();
  const callPolicy=(off,...args)=>api.call(off,args.map(String));
  const reinforcementReady=!castleData.isNull() &&
   Number(callPolicy(0xf19b30,manager,castleData,-1))<=0 &&
   Number(callPolicy(0xd55660,avatar))>0 && Number(callPolicy(0xd55640,avatar))>0 &&
   !ptr(callPolicy(0xd54cd0,avatar)).isNull();

  for(const donationOffset of [0x1d0,0x1d8]){
  const a=ptr(attacker).add(donationOffset).readPointer();
  if(!a.isNull()){
   const n=a.add(12).readS32();if(n<0||n>1000)throw Error('Donation bounds');
   for(let i=0;i<n;i++){
    const row=a.readPointer().add(i*8).readPointer();if(row.isNull())continue;
    donations.push({data:row.readPointer().add(24).readS32(),level:row.add(8).readS32()+1,count:row.add(12).readS32()});
   }
  }
  }
  policyMask(level,uint64(pb.add(0xfc72c0).toString()),uint64(pb.add(0xfc7670).toString()),uint64(pb.add(0xfc72f0).toString()),1,policyMaskBuffer);
  if(subdivisions===2)policyMask(level,uint64(pb.add(0xfc72c0).toString()),uint64(pb.add(0xfc7670).toString()),uint64(pb.add(0xfc72f0).toString()),2,policyHalfMaskBuffer);
  const map=level.add(level.add(0x42c).readS32()*8).readPointer();
  const progress=mode===null?null:rpc.exports.battleOutcome(level.toString(),mode);
  const recalledGroups=[];
  const side=level.add(0x420).readS32(),recallManager=level.add(0x68+8*side).readPointer();
  for(const donated of [false,true]){
   const array=ptr(callPolicy(0xf14bf0,recallManager,Number(donated))),n=array.add(12).readS32();
   if(n<0||n>100)throw Error('Recall group bounds');
   for(let i=0;i<n;i++){
    const group=array.readPointer().add(i*8).readPointer(),count=group.add(12).readS32(),units=[];
    if(count<0||count>1000)throw Error('Recall member bounds');
    for(let j=0;j<count;j++){
     const o=group.readPointer().add(j*8).readPointer(),hp=o.add(0x48).readPointer();
     const row={id:o.add(0x30).readS32(),data:o.add(24).readPointer().add(24).readS32(),level:o.add(0x138).readS32()+1};
     if(!hp.isNull()&&hp.readPointer().equals(pb.add(0x1862e50))){row.hp_raw=hp.add(0x20).readS32();row.max_hp_raw=hp.add(0x1c).readS32();}
     if(row.data>=28000000&&row.data<29000000){
      row.ability_ready=false;
      row.ability_used=policyAbilities.has(policyKey(o));
      row.ability_may_become_ready=!o.add(0x184).readU8()||!!o.add(0x185).readU8();
     }
     runtimeProperties(o,Object.assign(row,{kind:1}));
     units.push(row);
    }
    if(units.length)recalledGroups.push({source:donated?'donated':'army',index:i,units});
   }
  }
  let commandBudget=null,commandLimiter=null;
  if(mode!==null){
   const cm=ptr(mode).add(24).readPointer(),p=cm.add(0x20);
   const interval=Number(p.readS64()),window=Number(p.add(8).readS64()),previous=Number(p.add(16).readS64());
   const now=Math.floor((level.add(0x60).readS32()+1)*1000000/60),enabled=!!cm.add(0x38).readU8();
   commandBudget=enabled?Math.max(0,Math.floor((now-Math.max(now-window,previous))/interval)):100;
   commandLimiter={interval,window,previous,enabled,clock:level.add(0x60).readS32()};
  }

  return {recalled_groups:recalledGroups,command_budget:commandBudget,command_limiter:commandLimiter,battle_remaining_seconds:progress===null?null:progress.remaining_native,stars:progress===null?null:progress.stars,...(subdivisions===2?{deployment_mask_half:Array.from(new Uint8Array(policyHalfMaskBuffer.readByteArray(10000)))}:{}),map_size:[map.readS32(),map.add(4).readS32()],raw_bounds:[level.add(0x18).readS32(),level.add(0x1c).readS32()],entities,donations,reinforcement_ready:reinforcementReady,deployment_mask:Array.from(new Uint8Array(policyMaskBuffer.readByteArray(2500))),
   step:level.add(0x60).readS32(),placement_source:'native-troop-command-three-read-only-predicates'};
 }
};
'''

from .native_runtime_observation import SOURCE as RUNTIME_SOURCE
SOURCE += RUNTIME_SOURCE
