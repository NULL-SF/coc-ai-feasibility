"""Schedule traced native editor presentation functions, no authored widgets."""
from original_combat_hud import SOURCE as COMBAT_HUD

# The window-vector ownership follows the same original HUD assembly already
# used by CombatHUD. This component additionally owns LayoutsWindow (18493d0) and the original hero-change window
# (181ede0, constructor b6be80; analytics virtual 67b490 returns false).
WINDOW_SOURCE=COMBAT_HUD.replace('[0x1801180,0x180c258]',
                               '[0x1801180,0x180c258,0x18493d0,0x181ede0]')
WINDOW_SOURCE=WINDOW_SOURCE.replace('rpc.exports={',
    'rpc.exports={updateLayoutWindows(delta){attach();updateBattleWindows(delta);fitLayoutBackdrops();},')

# Original HUD::update 895eb2..895ef4 resolves window visibility from top to
# bottom before updating any view. Keep this editor-specific until combat QA.
WINDOW_SOURCE=WINDOW_SOURCE.replace(
 'const owner=hud();let removedTop=false;',
 """const owner=hud();let removedTop=false,blocked=false;
 const setVisible=new NativeFunction(base.add(0xaad390),'void',['pointer','int']);
 for(let a=owner.add(0x180).readPointer(),begin=owner.add(0x178).readPointer();a.compare(begin)>0;){
  a=a.sub(8);const w=a.readPointer();setVisible(w,blocked?0:1);
  if(!blocked)blocked=!!virtualCall(w,0x50,'bool',[],[]);
 }""")

# d38ee0 fits black_bg_fill at d3951e *before* moving the containing view
# at d39595. In this offscreen host that leaves the fill at the old dialog
# origin. Fit with the same whole native function once final transforms exist;
# never author a replacement background, coordinates, colors or texture.
WINDOW_SOURCE += r'''
const backdropName=Memory.allocUtf8String('black_bg_fill');
const findClip=new NativeFunction(base.add(0x10de240),'pointer',['pointer','pointer']);
const fitBackdrop=new NativeFunction(base.add(0xbd58c0),'void',['pointer']);
function fitLayoutBackdrops(){const owner=hud();
 for(let a=owner.add(0x178).readPointer();a.compare(owner.add(0x180).readPointer())<0;a=a.add(8)){
  const w=a.readPointer();if(!w.readPointer().equals(base.add(0x18493d0)))continue;
  const view=w.add(0x28).readPointer();if(!view.add(8).readU8())continue;
  const clip=view.add(0x90).readPointer();if(clip.isNull())continue;
  const fill=findClip(clip,backdropName);if(!fill.isNull())fitBackdrop(fill);
 }
}
'''

SOURCE=r'''
const b=Process.getModuleByName('libg.so').base;
const attach=new NativeFunction(Process.getModuleByName('liboffline_art_host.so').getExportByName('attach_component_thread'),'int',[]);
const editorUpdate=new NativeFunction(b.add(0x8a5820),'void',['pointer','float']);
// HUD::update 895a4c calls this whole original layout function before the
// context panel update. It places native Rotate / Mode controls on screen.
const placeContext=new NativeFunction(b.add(0x893eb0),'void',['pointer']);
const contextUpdate=new NativeFunction(b.add(0x88e4b0),'void',['pointer','float']);
const darkUpdate=new NativeFunction(b.add(0x8cf690),'void',['pointer','float']);
// Original GameMode::update bf818a..bf81d0 owns the live placement
// handler. Its virtual +10 invokes c8c140 -> c86b60: native occupancy checks
// and green/red base colors. Input dispatch alone only moves the sprite.
const getLevel=new NativeFunction(b.add(0xbf13f0),'pointer',['pointer']);
const blockedPlacement=new NativeFunction(b.add(0xf98d80),'uint8',['pointer']);
const clearHandler=new NativeFunction(b.add(0xbf13c0),'void',['pointer']);
const updateMessages=new NativeFunction(b.add(0x8b98e0),'void',['pointer','float']);
const bounds=new NativeFunction(b.add(0x10d8710),'void',['pointer','pointer','int']);
rpc.exports={
 offlineInputError(x,y){attach();const h=b.add(0x194b618).readPointer();
   // Host capability boundary: War Base editing starts a server-backed
   // transition (d36930 -> bf8ff0(4) -> c1f340). This isolated offline
   // component does not implement that server. Read the original tab's
   // actual bounds instead of accepting an input that strands the scene.
   for(let a=h.add(0x178).readPointer();a.compare(h.add(0x180).readPointer())<0;a=a.add(8)){
     const w=a.readPointer();if(!w.readPointer().equals(b.add(0x18493d0)))continue;
     const view=w.add(0x28).readPointer();if(!view.add(8).readU8())continue;
     const tabs=view.add(0x1b8).readPointer(),begin=tabs.add(8).readPointer(),end=tabs.add(16).readPointer();
     if(end.sub(begin).toInt32()<16)continue;
     const war=begin.add(8).readPointer();if(!war.add(8).readU8())continue;
     const rect=Memory.alloc(16);bounds(war,rect,1);
     const r=[0,4,8,12].map(o=>rect.add(o).readFloat());
     if(x>=r[0]&&x<=r[2]&&y>=r[1]&&y<=r[3])return '战争阵型入口已暂停：原版该流程需要服务器切场，当前离线宿主尚未支持。请使用 Home Village 布阵。';
   }return null;
 },
 inspectPresentation(){attach();const h=b.add(0x194b618).readPointer(),g=b.add(0x19514b0).readPointer();
   const handler=g.add(0x180).readPointer(),messages=h.add(0x140).readPointer(),windows=[];
   const rectOf=p=>{const r=Memory.alloc(16);bounds(p,r,1);return [0,4,8,12].map(o=>r.add(o).readFloat());};
   for(let a=h.add(0x178).readPointer();a.compare(h.add(0x180).readPointer())<0;a=a.add(8)){
    const w=a.readPointer();if(!w.readPointer().equals(b.add(0x18493d0)))continue;
    const view=w.add(0x28).readPointer(),root=view.add(0x90).readPointer();
    const fill=new NativeFunction(b.add(0x10de240),'pointer',['pointer','pointer'])(root,Memory.allocUtf8String('black_bg_fill'));
    windows.push({visible:!!view.add(8).readU8(),backdrop:fill.isNull()?null:rectOf(fill)});
   }
   let placement=null;
   if(!handler.isNull()&&handler.readPointer().equals(b.add(0x1832bf8))){
    const selected=handler.add(8).readPointer().readPointer(),colors=[];
    for(let a=handler.add(0x20).readPointer();a.compare(handler.add(0x28).readPointer())<0;a=a.add(8)){
     const node=a.readPointer();colors.push([9,10,11].map(o=>node.add(o).readU8()));
    }
    placement={legal:!!handler.add(0x55).readU8(),tiles:[selected.add(0x84).readFloat(),selected.add(0x88).readFloat()],colors};
   }
   return {placement,windows,messages:messages.isNull()?0:messages.add(0x88).readPointer().sub(messages.add(0x80).readPointer()).toInt32()/8};
 },
 updatePlacement(address,delta){attach();const game=ptr(address),handler=game.add(0x180).readPointer();
   if(handler.isNull())return;
   if(blockedPlacement(getLevel(game))){clearHandler(game);return;}
   new NativeFunction(handler.readPointer().add(0x10).readPointer(),'void',['pointer','float'])(handler,delta);
 },
 update(address,delta){attach();const game=ptr(address),h=b.add(0x194b618).readPointer();
   const mode=h.add(0x48).readS32();
   if(mode===4)editorUpdate(h.add(0x18+mode*8).readPointer(),delta);
   const messages=h.add(0x140).readPointer();
   if(!messages.isNull())updateMessages(messages,delta);
   placeContext(h);
   contextUpdate(h.add(0x130).readPointer(),delta);
   darkUpdate(h.add(0x120).readPointer(),delta);
   return {editing:!!game.add(0x1f3).readU8(),hud_mode:mode};
 },
 objects(address){attach();const level=ptr(address),manager=level.add(0x68).readPointer(),out=[];
   for(const kind of [0,4,10]){const a=manager.add(kind*8).readPointer();
    for(let i=0;i<a.add(12).readS32();i++){
      const p=a.readPointer().add(i*8).readPointer(),v=p.add(0x10).readPointer();
      if(v.isNull())continue;const s=v.add(0x10).readPointer();if(s.isNull())continue;
      const rect=Memory.alloc(16);bounds(s,rect,1);
      out.push({id:p.add(0x30).readS32(),data:p.add(0x18).readPointer().add(24).readS32(),kind,
        bounds:[0,4,8,12].map(k=>rect.add(k).readFloat())});
   }}return out;
 },
 controls(){attach();const h=b.add(0x194b618).readPointer(),c=h.add(0x130).readPointer();
   const selected=new NativeFunction(b.add(0x8ed000),'pointer',['pointer'])(b.add(0x194fc98).readPointer());
   const buttons=[];for(let a=c.add(0x98).readPointer();a.compare(c.add(0xa0).readPointer())<0;a=a.add(8)){
     const p=a.readPointer(),rect=Memory.alloc(16);bounds(p,rect,1);
     buttons.push({index:buttons.length,visible:!!p.add(8).readU8(),bounds:[0,4,8,12].map(k=>rect.add(k).readFloat())});
   }return {selected:selected.isNull()?null:selected.add(8).readPointer().add(0x18).readPointer().add(24).readS32(),
             visible:!!c.add(8).readU8(),buttons};
 }
};
'''
