'use strict';
const $=id=>document.getElementById(id),canvas=$('view'),ctx=canvas.getContext('2d');
let state=null,frameMeta=null,creating=false,streamAbort=null,decoder=null,epoch=0,queue=[],sending=false,pointer=null;
let expectedSession=new URLSearchParams(location.search).get('session');
let inputToken=null,boundBattle=null,binding=null,inputRecovering=false,pageActive=true;
let cameraBusy=false,cameraAwait=null,syncing=false,syncPromise=null,lastSyncKey=null,exitPending=false;
const error=e=>{$('error').textContent=e?.message||String(e||'')};
async function api(path,data){const id=expectedSession||state?.battle_id;if(path==='editor/export'&&id)path+='?battle_id='+encodeURIComponent(id);if(path==='editor/camera'&&id)data={...data,battle_id:id};return requestAPI(path,data)}
function show(s){if(state?.battle_id===s.battle_id&&s.camera_revision<state.camera_revision)return;
 if(state?.battle_id!==s.battle_id){cameraBusy=false;cameraAwait=null;exitPending=false;}
 if(pageActive&&!creating&&s.ready&&!s.error&&!s.editing&&(!expectedSession||expectedSession===s.battle_id)){if(s.editor_closed){if(!exitPending){exitPending=true;state=s;void syncCommitted(s,true);return;}}else{const key=s.battle_id+':'+s.commands_executed;if(lastSyncKey!==key){lastSyncKey=key;void syncCommitted(s);}}}
 state=s;if(s.battle_id)$('editorConfigLink').href=`configuration.html?source=editor&session=${encodeURIComponent(s.battle_id)}`;const ready=s.ready&&!s.error&&!creating&&!syncing;$('fit').disabled=$('zoomIn').disabled=$('zoomOut').disabled=!ready||!!pointer||cameraBusy;$('export').disabled=$('battle').disabled=$('configure').disabled=!ready||s.editing;$('create').disabled=creating||syncing;
 $('state').textContent=syncing?'正在保存阵型配置…':creating?'正在启动独立原版布阵会话…':s.error?'编辑会话出错':!s.ready?'尚未创建编辑会话。':s.editing?`防守 ${s.townhall||'?'} 本布阵 · 进攻 ${s.attacker_townhall||'?'} 本配队：使用画面内的原版 Save / Cancel，并完成原版确认。`:`防守 ${s.townhall||'?'} 本已退出编辑 · 进攻 ${s.attacker_townhall||'?'} 本配队。可导出当前已提交阵型，或从原版阵型窗口再次编辑。`;if(s.error)error(s.error);}
async function syncCommitted(s,leave=false){
 if(syncPromise){try{await syncPromise;}catch(e){if(leave)return;}if(leave&&pageActive){pageActive=false;stopStream();location.replace('original.html');}return;}
 const id=s.battle_id;syncing=true;
 $('state').textContent='正在保存阵型配置…';for(const button of document.querySelectorAll('.tools button'))button.disabled=true;
 syncPromise=api('editor/sync',{battle_id:id});
 try{await syncPromise;if(state?.battle_id!==id)return;if(leave&&pageActive){pageActive=false;stopStream();location.replace('original.html');}}
 catch(e){error('已保存阵型同步失败：'+e.message);}
 finally{syncPromise=null;syncing=false;if(pageActive&&state?.battle_id===id)show(state);}
}
function finishCamera(){if(cameraBusy&&cameraAwait!==null&&frameMeta?.battle_id===state?.battle_id&&frameMeta?.camera_revision===cameraAwait){cameraBusy=false;cameraAwait=null;show(state);}}
function draw(frame,meta){if(state&&meta.battle_id===state.battle_id&&meta.camera_revision>=state.camera_revision){ctx.drawImage(frame,0,0,1280,720);frameMeta=meta;window.editorLastFrame=performance.now();finishCamera();}frame.close?.();}
async function cameraChange(value){
 if(cameraBusy||pointer||creating||!state?.ready)return;
 const id=state.battle_id;cameraBusy=true;cameraAwait=null;error('');show(state);
 try{const s=await api('editor/camera',value);if(state?.battle_id!==id)return;show(s);cameraAwait=s.camera_revision;finishCamera();}
 catch(e){error(e);try{const s=await api('editor/state');if(state?.battle_id!==id)return;show(s);cameraAwait=s.camera_revision;finishCamera();}
  catch(recovery){cameraBusy=false;cameraAwait=null;show(state);error(recovery);}}
}
async function ensureInput(s){
 if(!pageActive||!s.ready||s.error||creating)return;
 if(inputToken&&boundBattle===s.battle_id)return;
 if(binding)return binding;
 const id=s.battle_id;
 binding=(async()=>{const value=await api('editor/input/bind',{battle_id:id});
  if(pageActive&&state?.battle_id===id&&!creating){inputToken=value.input_token;boundBattle=id;}
 })();
 try{await binding}finally{binding=null}
}
function stopStream(){epoch++;streamAbort?.abort();streamAbort=null;if(decoder){try{decoder.close()}catch(e){}}decoder=null;frameMeta=null;}
async function startStream(jpeg=false){stopStream();if(document.hidden)return;const current=epoch;streamAbort=new AbortController();const signal=streamAbort.signal,metas=new Map();let needKey=true,pendingJPEG=null,jpegBusy=false;
 let video=false,healthySince=performance.now();
 // A live HTTP connection or decoder can stop producing pictures without
 // rejecting read()/decode(). Recover presentation only; never replay input.
 const watchdog=setInterval(()=>{
  if(current!==epoch||signal.aborted)return;
  const now=performance.now();
  if(document.hidden||creating||syncing||!state?.ready||state.error){healthySince=now;return;}
  if(now-Math.max(healthySince,window.editorLastFrame||0)<6000)return;
  $('transport').textContent='画面停滞，正在重新连接…';
  startStream(video?true:jpeg);
 },1000);
 async function jpegPump(){if(jpegBusy)return;jpegBusy=true;try{while(pendingJPEG&&current===epoch){const p=pendingJPEG;pendingJPEG=null;const bitmap=await createImageBitmap(new Blob([p.data],{type:'image/jpeg'}));if(current===epoch)draw(bitmap,p.meta);else bitmap.close();}}finally{jpegBusy=false;}}
 try{video=!jpeg&&typeof VideoDecoder!=='undefined';if(video)video=(await VideoDecoder.isConfigSupported({codec:'vp8',optimizeForLatency:true})).supported;
  if(video){decoder=new VideoDecoder({output:f=>{const m=metas.get(f.timestamp);metas.delete(f.timestamp);if(current===epoch&&m)draw(f,m);else f.close();},error:()=>{if(current===epoch)startStream(true);}});decoder.configure({codec:'vp8',optimizeForLatency:true});}
  $('transport').textContent=video?'原版画面 · VP8 视频':'原版画面 · JPEG';
  const response=await fetch('/api/editor/'+(video?'video':'frames'),{signal,cache:'no-store'});if(!response.ok)throw Error('画面连接失败');const reader=response.body.getReader();let buffer=new Uint8Array(0);
  while(current===epoch){const {done,value}=await reader.read();if(done)throw Error('画面连接中断');const joined=new Uint8Array(buffer.length+value.length);joined.set(buffer);joined.set(value,buffer.length);buffer=joined;
   while(buffer.length>=12){if(String.fromCharCode(...buffer.subarray(0,4))!=='COCF')throw Error('画面协议错误');const h=new DataView(buffer.buffer,buffer.byteOffset,buffer.byteLength),hlen=h.getUint32(4,true),len=h.getUint32(8,true);if(hlen>65536||len>8*1024*1024)throw Error('画面长度无效');if(buffer.length<12+hlen+len)break;
    const meta=JSON.parse(new TextDecoder().decode(buffer.subarray(12,12+hlen))),data=buffer.slice(12+hlen,12+hlen+len);buffer=buffer.slice(12+hlen+len);if(meta.type==='heartbeat')continue;if(meta.type==='error')throw Error(meta.error);
    if(video){if(decoder.decodeQueueSize>6){decoder.reset();decoder.configure({codec:'vp8',optimizeForLatency:true});metas.clear();needKey=true;api('editor/video/keyframe',{}).catch(error);}if(needKey&&!meta.keyframe)continue;needKey=false;metas.set(meta.timestamp,meta);decoder.decode(new EncodedVideoChunk({type:meta.keyframe?'key':'delta',timestamp:meta.timestamp,data}));}
    else{pendingJPEG={data,meta};jpegPump().catch(error);}
   }
  }
 }catch(e){if(signal.aborted||current!==epoch)return;error(e);setTimeout(()=>{if(current===epoch)startStream(jpeg);},800);}finally{clearInterval(watchdog);}
}
async function flush(){if(sending||!queue.length)return;sending=true;const token=inputToken,id=boundBattle;
 try{while(queue.length){const events=queue.splice(0,128);const value=await api('editor/touch',{events,input_token:token});if(state?.battle_id===id)show(value);}}
 catch(e){queue=[];pointer=null;inputRecovering=true;error(e);
  try{await api('editor/input/reset',{battle_id:id,input_token:token});
   if(pageActive&&state?.battle_id===id){inputToken=null;await ensureInput(state);}
  }catch(recovery){error(recovery)}finally{inputRecovering=false;}
 }finally{sending=false;}}
function position(e){const r=canvas.getBoundingClientRect();return{x:Math.max(0,Math.min(1280,(e.clientX-r.left)*1280/r.width)),y:Math.max(0,Math.min(720,(e.clientY-r.top)*720/r.height))};}
function send(kind,p){if(!pointer)return;pointer.last=p;const event={kind,...p,id:0,battle_id:pointer.battle_id,camera_revision:pointer.camera_revision};
 // Preserve down/up and ordered movement; coalesce only consecutive unsent
 // motion samples from the same pointer, never deploy/save commands.
 if(kind==='move'&&queue.at(-1)?.kind==='move')queue[queue.length-1]=event;else queue.push(event);flush();}
canvas.onpointerdown=e=>{if(e.button!==0||pointer||creating||syncing||cameraBusy||inputRecovering||!inputToken||boundBattle!==state?.battle_id||!state?.ready||!frameMeta||frameMeta.battle_id!==state.battle_id||frameMeta.camera_revision!==state.camera_revision)return;e.preventDefault();error('');pointer={id:e.pointerId,battle_id:frameMeta.battle_id,camera_revision:frameMeta.camera_revision};canvas.setPointerCapture(e.pointerId);send('down',position(e));};
canvas.onpointermove=e=>{if(pointer?.id===e.pointerId){e.preventDefault();send('move',position(e));}};
canvas.onpointerup=e=>{if(pointer?.id===e.pointerId){send('up',position(e));pointer=null;canvas.releasePointerCapture(e.pointerId);}};
canvas.onpointercancel=e=>{if(pointer?.id===e.pointerId){send('cancel',position(e));pointer=null;}};
window.addEventListener('blur',()=>{
 if(!pointer)return;const id=pointer.id;send('cancel',pointer.last||{x:0,y:0});pointer=null;
 try{canvas.releasePointerCapture(id)}catch(e){}
});
canvas.oncontextmenu=e=>e.preventDefault();canvas.addEventListener('wheel',e=>{if(!e.ctrlKey)e.preventDefault();},{passive:false});
$('create').onclick=async()=>{if(creating||syncing)return;creating=true;error('');show(state||{});queue=[];pointer=null;inputToken=null;stopStream();try{const saved=await api('configuration/saved');if(!saved.scenario)throw Error('请先保存一份配置。');const s=await openEditorAPI({scenario:saved.scenario,expected_configuration_revision:saved.revision},text=>{$('state').textContent=text;});expectedSession=s.battle_id;history.replaceState(null,'',`editor.html?session=${encodeURIComponent(expectedSession)}`);creating=false;show(s);await ensureInput(s);startStream();}catch(e){creating=false;error(e);show(state||{});}};
$('fit').onclick=()=>cameraChange({op:'fit'});
for(const [id,factor] of [['zoomIn',1.25],['zoomOut',.8]])$(id).onclick=()=>cameraChange({op:'move',factor});
$('export').onclick=async()=>{try{error('');const value=await api('editor/export'),blob=new Blob([JSON.stringify(value.scenario,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='original-layout-battle.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(e){error(e);}};
$('battle').onclick=()=>{if(state?.ready&&!state.editing&&!syncing){error('');void syncCommitted(state,true);}};
async function poll(){if(!pageActive)return;try{const s=await api('editor/state');if(!pageActive)return;if(!creating){if(expectedSession&&s.battle_id!==expectedSession){stopStream();queue=[];pointer=null;inputToken=null;frameMeta=null;ctx.clearRect(0,0,1280,720);show({ready:false});error('布阵会话已被其他页面切换；请点击“编辑保存的阵型”重新载入。');setTimeout(poll,700);return;}if(!expectedSession&&s.ready){expectedSession=s.battle_id;history.replaceState(null,'',`editor.html?session=${encodeURIComponent(expectedSession)}`);}show(s);await ensureInput(s);if(s.ready&&!streamAbort)startStream();}}catch(e){if(!creating)error(e);}if(pageActive)setTimeout(poll,700);}
document.addEventListener('visibilitychange',()=>{if(document.hidden)stopStream();else if(pageActive&&state?.ready&&!creating)void startStream()});
poll();window.addEventListener('pageshow',()=>{if(!pageActive){pageActive=true;poll();}});window.addEventListener('pagehide',()=>{
 pageActive=false;
 if(inputToken&&boundBattle)navigator.sendBeacon('/api/editor/input/reset',JSON.stringify({battle_id:boundBattle,input_token:inputToken,revoke:true}));
 inputToken=null;queue=[];pointer=null;stopStream();
});

$('configure').onclick=()=>{if(state?.ready&&!state.editing)location.href=`configuration.html?source=editor&session=${encodeURIComponent(state.battle_id)}`;};

// Leave after the native commit has reached persistent configuration.
document.querySelector('nav a[href="original.html"]').onclick=event=>{if(state?.ready&&!state.editing){event.preventDefault();void syncCommitted(state,true);}};

$('importLayoutLink').onclick=e=>{if(state?.editing||creating||syncing){e.preventDefault();error('请先在原版界面保存或取消当前编辑，再导入阵型。');}};
