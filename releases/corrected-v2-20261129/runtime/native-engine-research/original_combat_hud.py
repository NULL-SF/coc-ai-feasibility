"""Whole original CombatHUD lifecycle, separate from account/SDK overlay updates.

Factory 0x894040 allocates/constructs 0x3d0 bytes and attaches to the existing
HUD display tree. Destruction 0x8940b0 removes and destroys that same child.
No visibility, inventory or gameplay fields are fabricated by this adapter.
"""
SOURCE = r'''
const base=Process.getModuleByName('libg.so').base;
const attach=new NativeFunction(Process.getModuleByName('liboffline_art_host.so').getExportByName('attach_component_thread'),'int',[]);
const create=new NativeFunction(base.add(0x894040),'uint8',['pointer'],{exceptions:'steal'});
const destroy=new NativeFunction(base.add(0x8940b0),'void',['pointer'],{exceptions:'steal'});
const update=new NativeFunction(base.add(0x8678d0),'void',['pointer','float'],{exceptions:'steal'});
// HUD::update 0x895d83..0x895d90 updates the contextual building-action panel.
const updateContext=new NativeFunction(base.add(0x88e4b0),'void',['pointer','float'],{exceptions:'steal'});
const updateDarkener=new NativeFunction(base.add(0x8cf690),'void',['pointer','float'],{exceptions:'steal'});
const bounds=new NativeFunction(base.add(0x10d8710),'void',['pointer','pointer','int'],{exceptions:'steal'});
const hud=()=>base.add(0x194b618).readPointer();
// HUD::update 0x895e71..0x89612e inlines this window-vector ownership.
// Restore that host bookkeeping for original ChangeTroopsWindow and the
// native confirmation popup used by End Battle. Each
// view update, close, detach, destructor and notification remains native.
const detachView=new NativeFunction(base.add(0x10d8990),'void',['pointer']);
const moveSlots=new NativeFunction(base.add(0x17ce750),'pointer',['pointer','pointer','size_t']);
function virtualCall(p,offset,result,args,values){return new NativeFunction(p.readPointer().add(offset).readPointer(),result,['pointer',...args],{exceptions:'steal'})(p,...values);}
function updateBattleWindows(delta,closeAll=false){
 const owner=hud();let removedTop=false;
 for(let a=owner.add(0x178).readPointer();a.compare(owner.add(0x180).readPointer())<0;){
  const w=a.readPointer(),end=owner.add(0x180).readPointer();
  if(![0x1801180,0x180c258].some(v=>w.readPointer().equals(base.add(v)))){a=a.add(8);continue;}
  const view=w.add(0x28).readPointer();
  if(closeAll)virtualCall(w,0x30,'void',[],[]);
  if(view.add(8).readU8())virtualCall(view,0x190,'void',['float'],[delta]);
  if(!w.add(0x24).readU8()||w.add(0x38).readFloat()!==0){a=a.add(8);continue;}
  for(let child=a.add(8);child.compare(end)<0;child=child.add(8)){
   const dependent=child.readPointer();if(dependent.add(0x70).readPointer().equals(w)){
    virtualCall(dependent,0x78,'void',[],[]);
    new NativeFunction(base.add(0xaadd60),'void',['pointer','pointer'])(dependent,ptr(0));
   }
  }
  if(virtualCall(w,0x98,'bool',[],[]))throw Error('Unexpected analytics in native battle menu');
  removedTop=removedTop||a.add(8).equals(end);
  detachView(view);virtualCall(w,8,'void',[],[]);
  const rest=end.sub(a.add(8)).toInt32();if(rest)moveSlots(a,a.add(8),rest);
  owner.add(0x180).writePointer(end.sub(8));
 }
 if(removedTop){let a=owner.add(0x180).readPointer(),begin=owner.add(0x178).readPointer();
  while(a.compare(begin)>0){a=a.sub(8);const w=a.readPointer();if(!w.add(0x24).readU8()){virtualCall(w,0xa8,'void',[],[]);break;}}
 }
}
rpc.exports={
 createCombatHud(){attach();const owner=hud();return {created:!!create(owner),pointer:owner.add(0x118).readPointer().toString()};},
 updateCombatHud(delta,presentationDelta=delta){attach();const child=hud().add(0x118).readPointer();if(child.isNull())throw Error('CombatHUD not created');updateBattleWindows(presentationDelta);updateContext(hud().add(0x130).readPointer(),delta);updateDarkener(hud().add(0x120).readPointer(),delta);try{update(child,delta);}catch(e){
  const pc=e.address?e.address.sub(base).toString():null;
  throw Error('Original CombatHUD update failed at '+pc+': '+e.message);
 }return child.toString();},
 destroyCombatHud(){attach();updateBattleWindows(0,true);destroy(hud());},
 inspectSettlement(){
  const child=hud().add(0x118).readPointer();if(child.isNull())return {visible:false};
  const result=child.add(0x2f0).readPointer();
  return {visible:!result.isNull(),pointer:result.toString(),
   vtable:result.isNull()?null:result.readPointer().sub(base).toString(),
   end_delay:child.add(0x2ec).readFloat(),
   screen:result.isNull()?null:result.add(0x90).readPointer().toString(),
   branch:result.isNull()?null:result.add(0xd0).readS32(),
   native_damage:result.isNull()?null:result.add(0x268).readS32(),
   animation_time:result.isNull()?null:result.add(0x2b4).readFloat(),
   fade_in:result.isNull()?null:result.add(0x2ac).readFloat(),
   phase:result.isNull()?null:result.add(0x2b0).readFloat()};
 },
 inspectBattleWindows(){const owner=hud(),out=[];for(let a=owner.add(0x178).readPointer();a.compare(owner.add(0x180).readPointer())<0;a=a.add(8)){const w=a.readPointer();out.push({pointer:w.toString(),vtable:w.readPointer().sub(base).toString(),closing:!!w.add(0x24).readU8(),phase:w.add(0x38).readFloat()});}return out;},
 hasBattleWindows(){const owner=hud();return !owner.add(0x178).readPointer().equals(owner.add(0x180).readPointer());},
 inspectCombatHud(){attach();const owner=hud(),child=owner.add(0x118).readPointer(),cards=[];
 if(!child.isNull()){
  let a=child.add(0x118).readPointer(),end=child.add(0x120).readPointer();
  while(a.compare(end)<0&&cards.length<1000){const c=a.readPointer().add(8).readPointer(),d=c.add(0x110).readPointer(),r=Memory.alloc(16);bounds(c,r,1);
   cards.push({pointer:c.toString(),data:d.isNull()?null:d.add(24).readS32(),count:c.add(0x104).readS32(),kind:c.add(0x220).readS32(),slot:c.add(0x224).readS32(),bounds:[0,4,8,12].map(k=>r.add(k).readFloat())});a=a.add(8);
  }
 }
 return {owner:owner.toString(),child:child.toString(),vtable:child.isNull()?null:child.readPointer().sub(base).toString(),selected:child.isNull()||child.add(0x138).readPointer().isNull()?-1:new NativeFunction(base.add(0x111e530),'int',['pointer'])(child.add(0x138).readPointer()),cards};}

};
'''


def attach(runtime):
    script=runtime.session.create_script(SOURCE)
    script.load()
    return script
