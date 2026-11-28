"""Pinned 18.647.5 read-only runtime timers; no reconstructed combat rules.

Offsets are justified in docs/RUNTIME_OBSERVATION_20261123.md. Timer units
remain explicit: spell getter milliseconds, clone/list native tick counters.
"""
SOURCE = r'''
const runtimeSpellRemaining=new NativeFunction(pb.add(0xf399b0),'int',['pointer']);
const runtimeAttackComponent=new NativeFunction(pb.add(0xf0ebe0),'pointer',['pointer']);
function runtimeProperties(o,row){
 const hp=o.add(0x48).readPointer();
 row.hp_status=hp.isNull()?'not_applicable':'unknown';
 row.runtime_present=true;
 row.runtime_effects=[];
 const attack=runtimeAttackComponent(o);
 if(!attack.isNull()){
  const count=attack.add(0x24).readS32();
  if(count<0||count>10)throw Error('Runtime attack target bounds');
  row.attack_targets=[];
  for(let i=0;i<count;i++){
   const target=attack.add(0x28+i*8).readPointer();
   if(!target.isNull())row.attack_targets.push({id:target.add(0x30).readS32(),data:target.add(24).readPointer().add(24).readS32(),slot:i});
  }
 }
 if(!hp.isNull()&&hp.readPointer().equals(pb.add(0x1862e50))){
  row.hp_status='known';
  // Native ordered damage-reduction list: f635fb -> 1077740.
  const count=hp.add(0x74).readS32();
  if(count<0||count>200000)throw Error('Runtime health effect bounds');
  const values=hp.add(0x68).readPointer(),timers=hp.add(0x78).readPointer(),delays=hp.add(0x88).readPointer();
  for(let i=0;i<count;i++)row.runtime_effects.push({type_id:0,attributes:{health_reduction_value:values.add(i*4).readS32(),effect_remaining_ticks:timers.add(i*4).readS32(),effect_activation_delay_ticks:delays.add(i*4).readS32()}});
 }
 if(row.kind===7&&o.readPointer().equals(pb.add(0x18620f0))){
  row.level=o.add(0x128).readS32()+1;
  row.effect_remaining_ms=runtimeSpellRemaining(o);
  row.effect_age_ticks=o.add(0x130).readS32();
 }
 if(row.kind===1&&o.readPointer().equals(pb.add(0x1860e80))){
  row.is_clone=!!o.add(0x17f).readU8();
  if(row.is_clone)row.lifetime_remaining_ticks=o.add(0x1c0).readS32();
 }
 const component=policyAbilityComponent(o);
 if(!component.isNull()){
  const count=component.add(0x24).readS32();
  if(count<0||count>200000)throw Error('Runtime ability bounds');
  const array=component.add(0x18).readPointer();
  for(let i=0;i<count;i++){
   const a=array.add(i*8).readPointer(),data=a.readPointer(),level=a.add(0x48).readS32();
   if(level<0||level>1000)throw Error('Runtime ability level bounds');
   const value=off=>data.add(off).readPointer().add(level*4).readS32();
   const clock=a.add(0xd0).readS32(),active=!!a.add(0xb9).readU8(),used=a.add(0xf4).readS32();
   const activating=!!a.add(0xbc).readU8()&&!a.add(0xbd).readU8(),deactivating=!!a.add(0xbe).readU8();
   const attrs={level:level+1,effect_active:active,effect_activation_count:used,
    effect_cooldown_remaining_ms:used?Math.max(0,value(0x298)-clock+a.add(0xe4).readS32()):0,
    effect_activation_pending:activating,effect_deactivation_pending:deactivating};
   if(active){
    attrs.effect_time_since_activation_ms=clock-a.add(0xe0).readS32();
    if(value(0x220)>0)attrs.effect_duration_remaining_ms=Math.max(0,value(0x220)-attrs.effect_time_since_activation_ms);
   }
   if(activating)attrs.effect_activation_delay_ms=Math.max(0,value(0x130)-clock+a.add(0x100).readS32());
   if(deactivating)attrs.effect_deactivation_delay_ms=Math.max(0,value(0x138)-clock+a.add(0x104).readS32());
   row.runtime_effects.push({type_id:data.add(24).readS32(),attributes:attrs});
  }
 }
 if(row.kind===4&&row.data>=12000000&&row.data<13000000){
  const trigger=o.add(0x78).readPointer();
  row.trap_triggered=trigger.isNull()?policyTriggered.has(policyKey(o)):!!trigger.add(0x28).readU8();
  // f3b850 marks a completed activation cycle, f3bd89 clears on rearm.
  // Spent traps can remain in the native manager; presence is independent.
  row.trap_spent=!!o.add(0x1dc).readU8();
 }
}
'''
