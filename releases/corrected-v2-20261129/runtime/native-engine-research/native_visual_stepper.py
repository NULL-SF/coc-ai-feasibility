"""Batch transport calls, retaining each original logic and visual tick and state."""
from android_native_bridge import SCRIPT
from render_original_scene import DRAW, NATIVE_CALL_CACHE
from native_fast_observer import SOURCE as FAST_OBSERVER
from native_command_queue import SOURCE as COMMAND_QUEUE


def create_stepper(runtime, command_observer, resource_observer=None, extra_source=None):
    native = SCRIPT.replace('rpc.exports={', 'return {').replace('rpc.exports.call(', 'nativeCall(')
    # The observer calls the same cached whole native entry-point wrapper.
    native = native.replace('const functions=new Map();', """const functions=new Map();
const attach=new NativeFunction(Process.getModuleByName('liboffline_art_host.so').getExportByName('attach_component_thread'),'int',[]);
function nativeCall(offset,args){return api.call(offset,args);}
let api;
""")
    native = native.replace('return {\n info()', 'return api={\n info()')
    native = native.replace('call(offset,args){let key=', "call(offset,args){if(attach()!==0)throw Error('ART attachment failed');let key=")
    start = DRAW.index(' const manager=', DRAW.index('},updateViews('))
    end = DRAW.index('},draw(', start)
    visual = DRAW[start:end]
    source = "const api=(()=>{" + native + "})();\n"
    source += NATIVE_CALL_CACHE
    source += "const m=Process.getModuleByName('libg.so');\nfunction updateViews(simulationDelta,realDelta,frameControls=false){" + visual + "}\n"
    source += """
// Native camera updates retain control of zoom limits, bounds and motion.

"""
    source += FAST_OBSERVER
    source += """rpc.exports={verifyObserver(level,mode,attacker,inventory,step){
 const slow=api.slowObserve(level,mode,attacker,inventory,step),fast=api.observe(level,mode,attacker,inventory,step);
 if(JSON.stringify(slow)!==JSON.stringify(fast))throw Error('Native snapshot differs from historical reader');return true;
},""" + COMMAND_QUEUE + """,names(addresses){return snapshotDataNames(addresses);
},snapshotPacked(level,mode,attacker,inventory,step){
 const pair=packedSnapshot(level,mode,attacker,inventory,step),result=new Uint8Array(pair[0].byteLength+pair[1].byteLength);
 result.set(new Uint8Array(pair[0]));result.set(new Uint8Array(pair[1]),pair[0].byteLength);return result.buffer;
},advancePacket(mode,level,attacker,inventory,start,count,visualTicks=true){
 const frames=rpc.exports.advancePacked(mode,level,attacker,inventory,start,count,visualTicks);
 const metadata=JSON.stringify(commandAPI.take()),text=Memory.allocUtf8String(metadata);
 const result=new Uint8Array(8+frames.byteLength+metadata.length),header=new DataView(result.buffer);
 header.setUint32(0,frames.byteLength,true);header.setUint32(4,metadata.length,true);
 result.set(new Uint8Array(frames),8);result.set(new Uint8Array(text.readByteArray(metadata.length)),8+frames.byteLength);
 return result.buffer;
},advancePacked(mode,level,attacker,inventory,start,count,visualTicks=true){
 const parts=[];let size=0;
 for(let i=0;i<count;i++){
  if(visualTicks)originalControlsTick(0.016);
  api.call(0x102eb00,[String(ptr(mode))]);
  if(visualTicks)updateViews(0.016,0.016);
  else {const g=m.base.add(0x19514b0).readPointer(),a=g.add(0x158);a.writeFloat(Math.fround(a.readFloat()+m.base.add(0x2a42f0).readFloat()));}
  const pair=packedSnapshot(level,mode,attacker,inventory,start+i+1);
  for(const part of pair){parts.push(part);size+=part.byteLength;}
  if(new DataView(pair[0]).getUint32(20,true))break;
 }
 const result=new Uint8Array(size);let offset=0;
 for(const part of parts){result.set(new Uint8Array(part),offset);offset+=part.byteLength;}
 return result.buffer;
},advance(mode,level,attacker,inventory,start,count){
let frames=[];
for(let i=0;i<count;i++){
 originalControlsTick(0.016);
 api.call(0x102eb00,[String(ptr(mode))]);
 updateViews(0.016,0.016);
 const frame=api.observe(level,mode,attacker,inventory,start+i+1);
 frames.push(frame);if(frame.ended)break;
}
return frames;
}};"""
    source += '\nconst commandAPI=(()=>{' + command_observer.replace('rpc.exports={', 'return {') + '})();\nrpc.exports={...rpc.exports,...commandAPI};'
    if resource_observer:
        source += '\nconst resourceAPI=(()=>{' + resource_observer.replace('rpc.exports={', 'return {') + '})();\nrpc.exports={...rpc.exports,...resourceAPI};'
    if extra_source:
        source += extra_source
    from original_combat_hud import SOURCE as HUD_SOURCE
    from original_combat_input import SOURCE as INPUT_SOURCE
    from original_deployment_feedback import SOURCE as FEEDBACK_SOURCE
    source += '\nconst combatHudAPI=(()=>{' + HUD_SOURCE.replace('rpc.exports={', 'return {') + '})();'
    source += '\nconst combatInputAPI=(()=>{' + INPUT_SOURCE.replace('rpc.exports={', 'return {') + '})();'
    source += '\nconst deploymentFeedbackAPI=(()=>{' + FEEDBACK_SOURCE.replace('rpc.exports={', 'return {') + '})();'
    source += r'''
let originalControlsEnabled=false;
function originalControlsTick(delta){if(originalControlsEnabled){combatInputAPI.pumpInput();combatHudAPI.updateCombatHud(delta);combatInputAPI.tickWorldInput(delta);}}
rpc.exports={...rpc.exports,...combatHudAPI,...combatInputAPI,...deploymentFeedbackAPI,
 presentationDefaults(game){const g=ptr(game),level=g.add(0x160).readPointer().add(0x10).readPointer();return {
  frame_seconds:cachedNative(m.base.add(0x6439e0),'float',[])(),
  logic_frame_cap:m.base.add(0x2a4500).readFloat(),ticks_per_second:m.base.add(0x2a457c).readFloat(),
  negative_tick_seconds:m.base.add(0x2a42f0).readFloat(),speed:level.add(0x3f4).readS32(),accumulator:g.add(0x158).readFloat()};},
 beginPresentationFrame(game,realDelta,accumulator){ptr(game).add(0x158).writeFloat(accumulator);if(originalControlsEnabled){combatInputAPI.pumpInput();combatInputAPI.tickWorldInput(realDelta);}},
 endPresentationFrame(game,simulationDelta,realDelta,accumulator){
  if(ptr(game).add(0x158).readFloat()!==accumulator)throw Error('Native frame accumulator differs');
  updateViews(simulationDelta,realDelta,true);return originalControlsEnabled&&combatHudAPI.hasBattleWindows();},
 initializeOriginalControls(game){combatInputAPI.bindInput(game);const result=combatHudAPI.createCombatHud();combatHudAPI.updateCombatHud(0);originalControlsEnabled=true;return result;},
 stopOriginalControls(){if(originalControlsEnabled){deploymentFeedbackAPI.clearDeploymentMessages();combatInputAPI.releaseInput();combatHudAPI.destroyCombatHud();originalControlsEnabled=false;}},
 cancelOriginalPointers(game){if(originalControlsEnabled){combatInputAPI.releaseInput();combatInputAPI.bindInput(game);}},
 refreshOriginalControls(delta=0,presentationDelta=delta){
  // Frida RPC may supply a null payload when invoked without arguments;
  // JS default parameters only replace undefined, not null.
  delta=delta??0;presentationDelta=presentationDelta??delta;
  if(!originalControlsEnabled)return false;
  combatHudAPI.updateCombatHud(delta,presentationDelta);
  return combatHudAPI.hasBattleWindows();
 }
};
'''
    script = runtime.session.create_script(source)
    script.load()
    return script
