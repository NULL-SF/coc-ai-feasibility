"""Route OS mouse events through original platform input, Stage and GameMode.

The whole original platform setters feed Input::update (0x1096d30), which
constructs authentic 0x58-byte events and dispatches its original listener list.
The offscreen host builds Input after Stage; bind() restores Stage registration
and registers the existing GameMode, using original add/remove functions.
"""
SOURCE = r'''
const base=Process.getModuleByName('libg.so').base;
const attach=new NativeFunction(Process.getModuleByName('liboffline_art_host.so').getExportByName('attach_component_thread'),'int',[]);
const add=new NativeFunction(base.add(0x10964c0),'void',['pointer','pointer'],{exceptions:'steal'});
const remove=new NativeFunction(base.add(0x1096ae0),'void',['pointer','pointer'],{exceptions:'steal'});
const down=new NativeFunction(base.add(0x12da250),'void',['int','int','int'],{exceptions:'steal'});
const move=new NativeFunction(base.add(0x12da360),'void',['int','int','int'],{exceptions:'steal'});
const up=new NativeFunction(base.add(0x12da3d0),'void',['int'],{exceptions:'steal'});
const update=new NativeFunction(base.add(0x1096d30),'void',['pointer'],{exceptions:'steal'});
const tickWorld=new NativeFunction(base.add(0x8ee480),'void',['pointer','float'],{exceptions:'steal'});
const getApp=new NativeFunction(base.add(0x63ef00),'pointer',[]);
let root=null,boundGame=null,lastCapture=false;
function dispatch(){try{update(root);}catch(e){
 const c=e.context,pc=c?.pc?c.pc.sub(base).toString():null;
 const registers=c?Object.fromEntries(['rax','rdi','rsi','rdx','rcx'].map(k=>[k,c[k]?.toString()])):{};
 // Unwinding a stolen native exception through Frida can itself fault. Keep
 // diagnostics to captured registers; do not walk that exception's stack.
 throw Error('Original input dispatch failed: '+e.message+' pc='+pc+' registers='+JSON.stringify(registers));
}}
Interceptor.attach(base.add(0x10fa440),{onLeave(v){lastCapture=!!v.toInt32();}});
const cancelStage=new NativeFunction(base.add(0x10fa700),'void',['pointer','int'],{exceptions:'steal'});
const cancelGame=new NativeFunction(base.add(0xbf4700),'void',['pointer','int'],{exceptions:'steal'});const active=new Map(),events=[];
function contains(pointer){let a=root.add(0x28).readPointer(),end=root.add(0x30).readPointer();while(a.compare(end)<0){if(a.readPointer().equals(pointer))return true;a=a.add(Process.pointerSize);}return false;}
Interceptor.attach(base.add(0xacef40),{onEnter(a){const data=a[0].add(0x110).readPointer();events.push({event:'original_card_callback',card:a[0].toString(),data:data.isNull()?null:data.add(24).readS32()});if(events.length>1000)events.shift();}});
rpc.exports={
 bindInput(game){
  attach();root=getApp().add(0x100).readPointer();const stage=base.add(0x195c078).readPointer(),controller=base.add(0x194b558).readPointer();
  if(boundGame&&contains(boundGame))remove(root,boundGame);
  const previous=controller.add(0x10).readPointer();
  if(!previous.isNull()&&!previous.equals(ptr(game))&&contains(previous))remove(root,previous);
  if(!contains(stage))add(root,stage);
  boundGame=ptr(game);if(!contains(boundGame))add(root,boundGame);
  active.clear();return {root:root.toString(),stage:stage.toString(),game:boundGame.toString()};
 },
 activePointerIds(){return Array.from(active.keys());},
 touch(game,kind,x,y,id){
  if(!['down','move','up','cancel'].includes(kind)||!Number.isFinite(x)||!Number.isFinite(y)||!Number.isInteger(id)||id<0||id>9)throw Error('Invalid mouse input');
  if(!root||!boundGame.equals(ptr(game)))throw Error('Input is not bound to this GameMode');
  if(kind==='down'&&active.has(id)||kind!=='down'&&!active.has(id))throw Error('Invalid pointer lifecycle');
  attach();x=Math.round(x);y=Math.round(y);
  if(kind==='cancel'){
   for(let slot=0;slot<10;slot++)if(root.add(slot*4).readS32()===id){cancelStage(base.add(0x195c078).readPointer(),slot+1);cancelGame(boundGame,slot+1);break;}
   up(id);
  }else if(kind==='down')down(x,y,id);else if(kind==='move')move(id,x,y);else {move(id,x,y);up(id);}
  dispatch();
  const route=kind==='down'?(lastCapture?'ui':'world'):active.get(id)?.route;
  if(kind==='up'||kind==='cancel'){dispatch();active.delete(id);}else active.set(id,{x,y,route});
  return {kind,x,y,id,route};
 },releaseInput(){attach();for(const id of active.keys()){for(let slot=0;slot<10;slot++)if(root.add(slot*4).readS32()===id){cancelStage(base.add(0x195c078).readPointer(),slot+1);cancelGame(boundGame,slot+1);break;}up(id);}if(root){dispatch();dispatch();if(boundGame&&contains(boundGame))remove(root,boundGame);}active.clear();boundGame=null;},pumpInput(){attach();if(root)dispatch();},tickWorldInput(delta){attach();tickWorld(base.add(0x194fc98).readPointer(),delta);},takeInputEvents(){return events.splice(0);}
};
'''


def attach(runtime):
    script=runtime.session.create_script(SOURCE)
    script.load()
    return script
