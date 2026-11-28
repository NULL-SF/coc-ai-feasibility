"""Shared complete original command factories/loaders; no UI input."""
SOURCE = r'''
queue(mode,level,action,xraw,yraw){
 const bindings={troop:[7885,0xe124b0],spell:[7739,0xdfc7e0],hero:[7641,0xe13080],ability:[7060,0xe2b710],siege:[7885,0xe124b0],reinforcement:[7853,0xe117a0],unload:[7183,0xe2bb90],recall:[7654,0xe13fc0],hero_mode:[7398,0xe20f40]};
 const [type,loader]=bindings[action.kind];
 const call=(offset,...args)=>api.call(offset,args.map(String));
 // The official selection command updates both the chosen castle transport
 // and its original HUD card. Execute that UI choice before queuing deployment;
 // it does not advance simulation time or consume another deployment decision.
 if(action.kind==='siege'||action.kind==='reinforcement'){
  const choice=ptr(api.alloc(24));
  const selected=action.kind==='reinforcement'?1:action.source==='donated'?0:action.data;
  call(0xe1f3a0,choice,selected,action.slot??0);
  const result=Number(call(0xe1f3d0,choice,level))|0;
  call(0xe1f390,choice);
  if(result!==0)throw Error('Original castle transport selection rejected: '+result);
 }
 const slot=ptr(api.alloc(8));
 if(action.kind==='ability'){const cmd=ptr(api.alloc(0x18));call(0xe2b320,cmd,0);slot.writePointer(cmd);}else call(0xe02c60,slot,type);
 const command=slot.readPointer();
 if(command.isNull())throw Error('Original command factory returned null: '+type);
 let value={base:{t:ptr(level).add(0x60).readS32()},d:action.data,x:xraw,y:yraw};
 if(action.kind==='troop'){value.a=false;value.s=0;}
 if(action.kind==='siege'){
  const source=action.source||'army',slot=action.slot??0;
  if(!['army','donated'].includes(source)||!Number.isInteger(slot)||slot<0||slot>=1000)throw Error('Invalid siege source/slot');
  value.a=source==='donated';value.s=slot;
 }
 if(action.kind==='spell'&&action.source==='donated')value.dl=action.donated_level;
 if(action.kind==='recall')value={base:{t:ptr(level).add(0x60).readS32()},a:action.source==='donated',i:action.group_index,x:xraw,y:yraw};
 if(action.kind==='hero_mode')value={base:{t:ptr(level).add(0x60).readS32()},h:action.data,m:action.mode};
 if(action.kind==='unload')value={t:ptr(level).add(0x60).readS32(),d:action.data};
 const text=Memory.allocUtf8String(JSON.stringify(value)),str=ptr(api.alloc(16));
 call(0x12c70e0,str,text);
 const json=call(0x113bc10,str,0,100);
 call(loader,command,json);
 call(0xe06550,ptr(mode).add(24).readPointer(),slot);
 return {pointer:command.toString(),command_type:type};
}
'''
