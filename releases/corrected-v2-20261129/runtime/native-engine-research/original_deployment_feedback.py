"""Original transient messages and deployment-indicator presentation updates."""
SOURCE = r'''
const base=Process.getModuleByName('libg.so').base;
const attach=new NativeFunction(Process.getModuleByName('liboffline_art_host.so').getExportByName('attach_component_thread'),'int',[]);
const updateMessages=new NativeFunction(base.add(0x8b98e0),'void',['pointer','float'],{exceptions:'steal'});
const updateIndicator=new NativeFunction(base.add(0x8f3910),'void',['pointer','pointer','float'],{exceptions:'steal'});
const updateBorder=new NativeFunction(base.add(0x77aee0),'void',['pointer','float'],{exceptions:'steal'});
const clearMessages=new NativeFunction(base.add(0x8b9720),'void',['pointer'],{exceptions:'steal'});
function messageOwner(){const hud=base.add(0x194b618).readPointer();return hud.isNull()?ptr(0):hud.add(0x140).readPointer();}
rpc.exports={
 updateDeploymentFeedback(game,delta){attach();const owner=messageOwner(),g=ptr(game);if(!owner.isNull())updateMessages(owner,delta);const scene=g.add(0x20);
  // These are the native presentation-only children of Scene::update. Calling
  // the enclosing 0x8f37a0 would also run builder-village command scheduling.
  for(let a=scene.add(0x18).readPointer();a.compare(scene.add(0x20).readPointer())<0;a=a.add(0x20))if(a.add(4).readU8())updateBorder(a.add(0x18).readPointer(),delta);
  updateIndicator(scene,g.add(0x160).readPointer(),delta);
  return (!owner.isNull()&&!owner.add(0x80).readPointer().equals(owner.add(0x88).readPointer()))||scene.add(8).readS32()!==0||scene.add(0xc).readFloat()>0;
 },
 clearDeploymentMessages(){attach();const owner=messageOwner();if(!owner.isNull()){clearMessages(owner);updateMessages(owner,0);}},
 inspectDeploymentFeedback(game){
  const owner=messageOwner(),messages=[],g=ptr(game),scene=g.add(0x20),parts=[];
  if(!owner.isNull())for(let a=owner.add(0x80).readPointer();a.compare(owner.add(0x88).readPointer())<0;a=a.add(8)){
   const item=a.readPointer(),view=item.readPointer();messages.push({pointer:item.toString(),elapsed:item.add(0x10).readFloat(),duration:item.add(0x14).readFloat(),alpha:view.add(0xc).readU8()});
  }
  for(let a=scene.add(0x18).readPointer();a.compare(scene.add(0x20).readPointer())<0;a=a.add(0x20)){
   const border=a.add(0x18).readPointer();parts.push({village:a.readS32(),active:!!a.add(4).readU8(),pointer:border.toString(),vtable:border.readPointer().sub(base).toString()});
  }
  return {messages,indicator:{state:scene.add(8).readS32(),alpha:scene.add(0xc).readFloat(),elapsed:scene.add(0x10).readFloat(),parts}};
 }
};
'''

def attach(runtime):
    script=runtime.session.create_script(SOURCE)
    script.load()
    return script
