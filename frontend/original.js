/* Presentation and controls only. Original engine and full AI data stay server-side. */
const $=id=>document.getElementById(id);
const names={4000000:'野蛮人',4000001:'弓箭手',4000002:'哥布林',4000003:'巨人',4000004:'炸弹人',4000005:'气球',4000006:'法师',4000007:'天使',4000008:'飞龙',4000013:'戈仑石人',4000015:'女巫',28000000:'野蛮人之王',28000001:'弓箭女皇',28000002:'大守护者',26000001:'治疗',26000002:'狂暴',26000003:'弹跳',26000005:'冰冻',26000009:'毒药',26000010:'地震'};
let state=null,selected=null,playing=false,demo=false,busy=false,creating=false,playPending=false,manuallyPaused=false,chosen=null,townhallDirty=false,pending=[];
let pollBusy=false,sendingInputs=false,cameraBusy=false,cameraPending=null,cameraRecovery=null;
let streamAbort=null,streamEpoch=0,decoder=null,needKey=true,lastKeyRequest=0,jpegPending=null,jpegDecoding=false;
let streamRecovering=false;
let pendingFrame=null,paintScheduled=false,frameMeta=null,presented=0,receivedBytes=0,transportMode='';
let localView={scale:1,dx:0,dy:0},nativeCommit=null,commitTimer=null,commitWanted=false,previewScheduled=false;
const pointers=new Map();let gestureMoved=false,spaceHeld=false,overviewMode=true;
const context=$('frame').getContext('2d',{alpha:false,desynchronized:true});
function status(text,error=false){$('status').textContent=text;$('status').dataset.error=String(error);$('status').title=''}
function engineError(error){stopStream();status('原版展示进程异常，战斗已停止。请重新载入战斗。',true);$('status').title=String(error);$('connection').textContent='展示异常';$('connection').dataset.ready='false'}
async function api(path,data){return requestAPI(path,data)}
function controls(){const unavailable=!state?.frame||!!state?.error,ended=!!state?.frame?.ended;for(const id of ['create','townhall','attackTownhall'])$(id).disabled=busy||creating||!chosen;for(const id of ['step','fast'])$(id).disabled=busy||creating||playing||unavailable||ended;for(const id of ['deploy','debugUnit'])$(id).disabled=busy||creating||unavailable||ended;$('play').disabled=busy||creating||unavailable||ended||playPending;$('play').textContent=playing?'暂停':'开始推进';$('ability').disabled=busy||creating||unavailable||ended||!selected||Math.floor(selected/1000000)!==28;}
let lastArmy='',lastLog='';
function show(value){showComputeBackend(value.compute);if(state&&value.battle_id===state.battle_id&&value.frame?.step<state.frame?.step)return;if(state&&value.battle_id!==state.battle_id)resetView();state=value;if(value.townhall){$('loadedTownhall').textContent=`当前战斗：进攻 ${value.attacker_townhall||value.townhall} 本 · 防守 ${value.townhall} 本`;if(!townhallDirty&&!creating&&!busy){$('townhall').value=String(value.townhall);$('attackTownhall').value=String(value.attacker_townhall||value.townhall);updateConfigurationLinks()}}playing=!!value.playing;demo=!!value.demo;const f=value.frame;if(value.error)engineError(value.error);if(!f){controls();return;}$('legacyArmy').hidden=!!value.original_controls;$('nativeControls').hidden=!value.original_controls;
 for(const item of value.inventory_metadata||[])if(!names[item.data])names[item.data]=item.name;
 $('stats').textContent=`第 ${f.step.toLocaleString()} 步 · ${(f.clock*.016).toFixed(2)} 秒 · 摧毁 ${f.destruction}%`;
 $('modeName').textContent=value.mode_info?.battle_mode==='clan_war'?'部落战 · 单次进攻':'普通进攻';
 $('battleState').textContent=value.error?'展示异常，已停止':f.ended?'战斗结束':playing?'进行中':'已暂停';$('nextConfiguration').hidden=!f.ended;
 if(!f.inventory.some(i=>i.data===selected))selected=f.inventory[0]?.data;
 const key=f.inventory.map(i=>i.data).join(',');
 if(key!==lastArmy){lastArmy=key;$('army').replaceChildren();$('debugUnit').replaceChildren();for(const item of f.inventory){const b=document.createElement('button');b.dataset.data=item.data;b.onclick=()=>{selected=item.data;show(state)};$('army').append(b);$('debugUnit').append(new Option(names[item.data]||String(item.data),item.data))}}
 $('debugUnit').value=String(selected);
 for(const item of f.inventory){const b=$('army').querySelector(`[data-data="${item.data}"]`),hero=Math.floor(item.data/1000000)===28;const label=`${names[item.data]||item.data} · ${item.level}级${hero?'':' ×'+item.count}`;if(b.textContent!==label)b.textContent=label;b.classList.toggle('selected',item.data===selected);b.classList.toggle('empty',!hero&&!item.count)}
 const log=(value.commands||[]).map(c=>`${c.clock} · ${names[c.data]||c.data} → ${c.result===0?'成功':'原版拒绝 '+c.result}`).join('\n');if(log!==lastLog){lastLog=log;$('log').textContent=log||'尚未部署';$('log').scrollTop=$('log').scrollHeight}
 if(value.error)engineError(value.error);controls();
}
function syncTownhall(){const th=chosen?.layout?.buildings?.find(b=>b.data===1000001);if(th)$('townhall').value=String(th.lvl+1);$('attackTownhall').value=String((chosen?.attacker?.town_hall_lvl??th.lvl)+1);updateConfigurationLinks()}
function updateConfigurationLinks(){const th=$('townhall').value;$('importLayoutLink').href=`configuration.html?import_layout=1&townhall=${encodeURIComponent(th)}&attacker_townhall=${encodeURIComponent($('attackTownhall').value)}#defenseCastle`;for(const [id,anchor] of [['attackConfig','attackArmy'],['defenseConfig','defenseCastle']])$(id).href=`configuration.html?townhall=${encodeURIComponent(th)}&attacker_townhall=${encodeURIComponent($('attackTownhall').value)}#${anchor}`;}
async function openLayout(event){event.preventDefault();if(busy||creating||!chosen)return;const th=+$('townhall').value,attackTH=+$('attackTownhall').value;busy=true;controls();status(`正在载入 ${th} 本原版布阵…`);
 try{const source=await api('configuration/saved');const currentTH=source.scenario.layout.buildings.find(b=>b.data===1000001).lvl+1;const scenario=currentTH===th&&source.scenario.attacker.town_hall_lvl+1===attackTH?source.scenario:(await api('configuration/edit',{scenario:source.scenario,operation:{op:'input_configuration',defender_townhall:th,attacker_townhall:attackTH}})).scenario;const loaded=await openEditorAPI({scenario,expected_configuration_revision:source.revision,check_defense_bounds:true,view_only:true},text=>status(text));location.href=`editor.html?session=${encodeURIComponent(loaded.battle_id)}`;}
 catch(e){status('布阵载入失败：'+e.message,true);busy=false;controls();}
}
$('attackTownhall').onchange=$('townhall').onchange=()=>{townhallDirty=true;updateConfigurationLinks()};$('openLayout').onclick=openLayout;
async function create(){if(busy||creating||!chosen)return;let scenario=chosen,created=false;const townhall=+$('townhall').value,attackTH=+$('attackTownhall').value;
 creating=true;busy=true;playing=false;pending=[];stopStream();resetView();controls();$('loading').hidden=false;$('progress').textContent='正在读取当前配置…';status('正在创建原版战场；复用常驻引擎，首次启动较慢。');let progressBusy=false,submitted=false;
 const timer=setInterval(async()=>{if(progressBusy||!submitted)return;progressBusy=true;try{const p=await api('progress');if(creating&&p.active)$('progress').textContent=`已等待 ${Math.floor(p.elapsed)} 秒 · ${p.stage}`}catch(e){if(creating)$('progress').textContent='进度连接中断，正在等待创建结果…'}finally{progressBusy=false}},1000);
 try{const saved=await api('configuration/saved');scenario=saved.scenario;$('progress').textContent='正在准备所选本数的配置…';const prepared=await api('configuration/edit',{scenario,operation:{op:'input_configuration',defender_townhall:townhall,attacker_townhall:attackTH}});scenario=prepared.scenario;submitted=true;$('progress').textContent='正在创建原版场景…';show(await api('create',{scenario,persist_configuration:true,expected_configuration_revision:saved.revision,view_only:true}));chosen=scenario;townhallDirty=false;syncTownhall();created=true;const pendingDefense=Number(sessionStorage.getItem('pendingDefenseConfiguration'));if(pendingDefense&&saved.revision>=pendingDefense)sessionStorage.removeItem('pendingDefenseConfiguration');manuallyPaused=false;demo=false;startStream();status( `进攻 ${attackTH} 本进攻 · 防守 ${townhall} 本战场已就绪（按输入等级）。选择兵种后点击部署。`)}
 catch(e){clearInterval(timer);$('loading').hidden=true;status(e.message,true);try{
  // A rejected or lost create response must not strand the old display. Read
  // authoritative state; do not replay an ambiguously executed create POST.
  const current=await api('view-state');show(current);
  if(current.frame&&!current.error){chosen=(await api('scenario')).scenario;townhallDirty=current.townhall!==townhall||current.attacker_townhall!==attackTH;$('townhall').value=String(townhall);$('attackTownhall').value=String(attackTH);updateConfigurationLinks();startStream();}
 }catch(recovery){status(e.message+'；重新连接失败：'+recovery.message,true)}}finally{clearInterval(timer);creating=false;busy=false;$('loading').hidden=true;controls();if(created)void cameraChange({op:'fit'})}
}
async function startPlayback(enabled,presets=demo){if(playPending)return;playPending=true;controls();try{show(await api('play',{playing:enabled,demo:presets,view_only:true}));status(playing?'战斗进行中。默认最广视角，点 ＋ / − 查看细节。':'已暂停。每一步数据仍保留，可逐步推进。')}catch(e){status(e.message,true)}finally{playPending=false;controls()}}
async function advance(steps){if(busy||!state||state.frame.ended)return;busy=true;controls();try{const step=state.frame.step;let actions=pending.splice(0,Math.max(steps,20));if(demo)actions=(chosen.actions||[]).filter(a=>a.step>=step&&a.step<step+steps).map(a=>({...a,offset:a.step-step}));show(await api('advance',{steps,actions,expected_battle_id:state.battle_id,view_only:true}));status('已由原版推进，当前暂停。')}catch(e){status(e.message,true)}finally{busy=false;controls()}}
async function flushInputs(){if(sendingInputs||!playing||!pending.length)return;sendingInputs=true;try{await api('enqueue',{actions:pending.splice(0,20)});status('部署已提交，等待原版执行。')}catch(e){status(e.message,true)}finally{sendingInputs=false;if(pending.length&&playing)queueMicrotask(flushInputs)}}
async function deploy(position){if(creating||!selected||!state||state.frame.ended)return;const hero=Math.floor(selected/1000000)===28;if(!hero&&!state.frame.inventory.find(i=>i.data===selected)?.count){status('该兵种或法术已用完。',true);return}demo=false;const qty=selected>=26000000?1:Math.max(1,Math.min(20,+$('quantity').value));if(pending.length+qty>100)return;
 for(let i=0;i<qty;i++)pending.push({kind:hero?'hero':selected>=26000000?'spell':'troop',data:selected,battle_id:state.battle_id,...position});
 if(playing)flushInputs();else if(!manuallyPaused){await startPlayback(true,false);flushInputs()}else advance(Math.min(20,pending.length));
}

let nativeInputChain=Promise.resolve(),nativePacketBusy=false,nativePacketTimer=null;
const nativePacketQueue=[];
function flushNativePacket(){
 clearTimeout(nativePacketTimer);nativePacketTimer=null;
 if(nativePacketBusy||!nativePacketQueue.length)return;
 const batch=nativePacketQueue.splice(0,128);nativePacketBusy=true;
 void api('touch',{events:batch.map(item=>item.event),view_only:true}).then(result=>{
  if(batch[0].record.episode===state?.battle_id)show(result);
  batch.forEach((item,index)=>{
   const info=result.inputs[index],record=item.record;
   if(info?.kind==='down'){
    record.sent=true;record.route=info.route;
    if(record.route==='world'&&!record.ended&&!record.cancelled&&!record.moved){
     const remaining=Math.max(0,250-(performance.now()-record.started));
     setTimeout(()=>{if(record.episode===state?.battle_id&&!record.ended&&!record.cancelled&&!record.moved&&!playing&&!manuallyPaused)void startPlayback(true,false)},remaining);
    }
   }
   if(info?.kind==='up'||info?.kind==='cancel')record.sent=false;
   item.resolve();
  });
 }).catch(error=>{status(error.message,true);for(const item of batch)item.resolve();})
 .finally(()=>{nativePacketBusy=false;if(nativePacketQueue.length)flushNativePacket()});
}
function sendNativePointer(record,kind,point){
 if(record.episode!==state?.battle_id||creating)return Promise.resolve();
 const event={kind,x:Math.max(0,Math.min(1280,point.x)),y:Math.max(0,Math.min(720,point.y)),id:0,
  battle_id:record.episode,camera_revision:record.camera,moved:!!record.moved,auto_play:!manuallyPaused};
 const promise=new Promise(resolve=>nativePacketQueue.push({event,record,resolve}));
 nativeInputChain=promise;
 if(!nativePacketBusy&&!nativePacketTimer)nativePacketTimer=setTimeout(flushNativePacket,8);
 return promise;
}
function moveNativePointer(record,point){
 record.latest=point;
 if(record.moveQueued)return;
 record.moveQueued=true;
 setTimeout(()=>{if(record.ended){record.moveQueued=false;return}sendNativePointer(record,'move',record.latest).finally(()=>{record.moveQueued=false})},16);
}
function tapNativePointer(point){
 const record={episode:state?.battle_id,camera:frameMeta?.camera_revision,started:performance.now(),ended:true};
 sendNativePointer(record,'down',point);return sendNativePointer(record,'up',point);
}

function identity(v){return Math.abs(v.scale-1)<1e-5&&Math.abs(v.dx)<.02&&Math.abs(v.dy)<.02}
function renderRect(){const v=$('viewport'),r=v.getBoundingClientRect(),width=Math.min(v.clientWidth,v.clientHeight*16/9),height=width*9/16;return {width,height,left:r.left+v.clientLeft+(v.clientWidth-width)/2,top:r.top+v.clientTop+(v.clientHeight-height)/2,offsetX:(v.clientWidth-width)/2,offsetY:(v.clientHeight-height)/2}}
function applyPreview(){if(previewScheduled)return;previewScheduled=true;requestAnimationFrame(()=>{previewScheduled=false;const r=renderRect(),c=$('frame');c.style.width=r.width+'px';c.style.height=r.height+'px';c.style.left=r.offsetX+'px';c.style.top=r.offsetY+'px';c.style.transform=`matrix(${localView.scale},0,0,${localView.scale},${localView.dx*r.width/1280},${localView.dy*r.height/720})`;window.lastPreviewAt=performance.now()})}
function resetView(){overviewMode=true;cameraRecovery=null;frameMeta=null;if(pendingFrame){pendingFrame.frame.close?.();pendingFrame=null}localView={scale:1,dx:0,dy:0};nativeCommit=null;cameraBusy=false;cameraPending=null;commitWanted=false;clearTimeout(commitTimer);pointers.clear();applyPreview()}
function zoomAt(factor,x=640,y=360){if(cameraRecovery)return;const base=frameMeta?.camera?.zoom||state?.camera?.zoom||1;const next=Math.max(.1/base,Math.min(3/base,localView.scale*factor));factor=next/localView.scale;localView={scale:next,dx:x-factor*(x-localView.dx),dy:y-factor*(y-localView.dy)};applyPreview()}
function scheduleCommit(delay=100){clearTimeout(commitTimer);commitTimer=setTimeout(()=>commitView(),delay)}
async function commitView(){if(creating||cameraRecovery||!frameMeta||identity(localView))return;if(nativeCommit||pointers.size){commitWanted=true;return}cameraBusy=true;commitWanted=false;const snapshot={...localView};const commit={base:frameMeta.camera_revision,battle_id:frameMeta.battle_id,requested:snapshot,ack:null};nativeCommit=commit;
 try{const result=await api('camera',{op:'viewport',scale:snapshot.scale,dx:snapshot.dx,dy:snapshot.dy,base_camera_revision:frameMeta.camera_revision,view_only:true});if(nativeCommit!==commit)return;nativeCommit.ack=result.camera_revision;nativeCommit.applied=result.applied_transform;nativeCommit.pose=result.camera;queuePaint();}
 catch(e){if(nativeCommit!==commit)return;if(!e.httpStatus){void recoverCamera(commit);return}nativeCommit=null;cameraBusy=false;status('视角同步失败：'+e.message,true);try{show(await api('view-state'));requestKeyframe()}catch(ignore){}}
}
async function cameraChange(value){if(creating||cameraRecovery||!state)return;if(value.op==='fit'){overviewMode=true;if(nativeCommit){cameraPending=value;return}cameraBusy=true;const commit={base:frameMeta?.camera_revision,battle_id:state.battle_id,requested:{...localView},ack:null,fit:true};nativeCommit=commit;try{const r=await api('camera',{op:'fit',view_only:true});if(nativeCommit!==commit)return;nativeCommit.ack=r.camera_revision;nativeCommit.applied=r.applied_transform;queuePaint()}catch(e){if(nativeCommit!==commit)return;if(!e.httpStatus){void recoverCamera(commit);return}nativeCommit=null;cameraBusy=false;status(e.message,true)}}else{if(value.factor)zoomAt(value.factor);localView.dx+=value.dx||0;localView.dy+=value.dy||0;applyPreview();scheduleCommit(0)}}
// A failed POST may already have changed the native camera. Re-read the
// authoritative pose and obtain a fresh frame; never replay that POST blindly.
async function recoverCamera(commit){
 if(nativeCommit!==commit)return;
 const wasOverview=overviewMode;resetView();overviewMode=wasOverview;const recovery={ready:false};cameraRecovery=recovery;cameraBusy=true;
 status('连接中断，正在重新连接并同步视角…');$('connection').textContent='重新连接…';$('connection').dataset.ready='false';
 for(let attempt=0;cameraRecovery===recovery;attempt++){
  try{const fresh=await api('view-state');if(cameraRecovery!==recovery)return;show(fresh);
   cameraRecovery=recovery;cameraBusy=true;recovery.battle_id=fresh.battle_id;recovery.revision=fresh.camera_revision;recovery.ready=true;
   void startStream();return;
  }catch(e){if(cameraRecovery!==recovery)return;await new Promise(resolve=>setTimeout(resolve,Math.min(2000,250*2**Math.min(attempt,3))))}
 }
}
function receiveFrame(frame,meta){if(state&&meta.battle_id!==state.battle_id){frame.close?.();return}if(pendingFrame)pendingFrame.frame.close?.();pendingFrame={frame,meta};queuePaint()}
function queuePaint(){if(paintScheduled)return;paintScheduled=true;requestAnimationFrame(paint)}
function paint(){paintScheduled=false;if(!pendingFrame)return;const {frame,meta}=pendingFrame;if(meta.battle_id!==state?.battle_id){frame.close?.();pendingFrame=null;return}
 if(cameraRecovery&&(!cameraRecovery.ready||meta.battle_id!==cameraRecovery.battle_id||meta.camera_revision<cameraRecovery.revision)){frame.close?.();pendingFrame=null;return}
 // Another tab can move the shared camera after our request was acknowledged.
 // Adopt that newer authoritative pose instead of waiting forever for an old
 // revision which a latest-frame snapshot client can no longer receive.
 if(nativeCommit&&nativeCommit.ack!==null&&meta.camera_revision>nativeCommit.ack){nativeCommit=null;cameraBusy=false;cameraPending=null;commitWanted=false;localView={scale:1,dx:0,dy:0};applyPreview()}
 if(nativeCommit){if(nativeCommit.ack===null&&meta.camera_revision>nativeCommit.base)return;if(nativeCommit.ack!==null&&meta.camera_revision===nativeCommit.ack){const a=nativeCommit.applied;const unchanged=Math.abs(localView.scale-nativeCommit.requested.scale)<1e-5&&Math.abs(localView.dx-nativeCommit.requested.dx)<.05&&Math.abs(localView.dy-nativeCommit.requested.dy)<.05;if(nativeCommit.fit||(!pointers.size&&unchanged))localView={scale:1,dx:0,dy:0};else{const ratio=localView.scale/a.scale;localView={scale:ratio,dx:localView.dx-ratio*a.dx,dy:localView.dy-ratio*a.dy}}nativeCommit=null;cameraBusy=false;applyPreview();if(cameraPending){const v=cameraPending;cameraPending=null;queueMicrotask(()=>cameraChange(v))}else if(commitWanted||!identity(localView))scheduleCommit(100)}else if(meta.camera_revision!==nativeCommit.base){frame.close?.();pendingFrame=null;return}}
 else if(frameMeta&&meta.camera_revision<frameMeta.camera_revision){frame.close?.();pendingFrame=null;return}
 else if(frameMeta&&meta.camera_revision!==frameMeta.camera_revision){localView={scale:1,dx:0,dy:0};applyPreview()}
 context.drawImage(frame,0,0,1280,720);frame.close?.();pendingFrame=null;frameMeta=meta;presented++;window.lastFrameAt=performance.now();$('connection').textContent=transportMode==='vp8'?'清晰视频':'兼容画面';$('connection').dataset.ready='true';if(streamRecovering){streamRecovering=false;status(state?.frame?.ended?'战斗结束。':playing?'战斗进行中。':'已暂停。')}if(cameraRecovery){cameraRecovery=null;cameraBusy=false;status('已重新连接，视角已同步。')}
}
async function requestKeyframe(){const now=performance.now();if(now-lastKeyRequest<1000)return;lastKeyRequest=now;try{await api('video/keyframe',{})}catch(e){}}
async function waitForVideoDecoder(active,signal){
 // Forwarded responses arrive in bursts. Let the decoder consume the burst
 // without resetting its reference frames and waiting for another keyframe.
 while(!signal.aborted&&active.state==='configured'&&active.decodeQueueSize>3){
  await new Promise(resolve=>{let timer;const done=()=>{clearTimeout(timer);active.removeEventListener('dequeue',done);signal.removeEventListener('abort',done);resolve()};active.addEventListener('dequeue',done,{once:true});signal.addEventListener('abort',done,{once:true});timer=setTimeout(done,100)});
 }
}
function stopStream(){streamEpoch++;streamAbort?.abort();streamAbort=null;if(decoder){try{decoder.close()}catch(e){}decoder=null}if(pendingFrame){pendingFrame.frame.close?.();pendingFrame=null}jpegPending=null}
async function jpegPump(epoch){if(jpegDecoding)return;jpegDecoding=true;try{while(jpegPending&&epoch===streamEpoch){const p=jpegPending;jpegPending=null;const bitmap=await createImageBitmap(new Blob([p.data],{type:'image/jpeg'}));if(epoch===streamEpoch)receiveFrame(bitmap,p.meta);else bitmap.close()}}finally{jpegDecoding=false;if(jpegPending)queueMicrotask(()=>jpegPump(streamEpoch))}}
async function startStream(forceJPEG=false){stopStream();if(state?.error){engineError(state.error);return}if(document.hidden)return;const epoch=streamEpoch;streamAbort=new AbortController();const signal=streamAbort.signal;const metadata=new Map();
 const started=performance.now();let lastBytesAt=started,bufferedPicture=false;
 const watchdog=setInterval(()=>{
  if(signal.aborted||epoch!==streamEpoch||creating||document.hidden)return;
  if(state?.error){engineError(state.error);return}
  const now=performance.now(),frameAge=now-Math.max(started,window.lastFrameAt||0),receiving=now-lastBytesAt<8000;
  const pendingPicture=!frameMeta||frameMeta.battle_id!==state?.battle_id||playing||state?.revision>frameMeta.revision;
  // A partial JPEG over a slow tunnel is progress, not a stalled decoder.
  // Heartbeats also keep an already displayed paused/end frame healthy.
  // Bytes arriving alone must not suppress recovery indefinitely: a forwarded
  // video response can trickle while never producing a displayable frame.
  if((pendingPicture&&frameAge>30000)||(frameAge>8000&&!(receiving&&(bufferedPicture||!pendingPicture)))){streamRecovering=true;status('画面停滞，正在重新连接…');void startStream(true)}
 },1000);
 try{let video=!forceJPEG&&new URLSearchParams(location.search).get('video')!=='jpeg'&&typeof VideoDecoder!=='undefined';if(video)video=(await VideoDecoder.isConfigSupported({codec:'vp8',optimizeForLatency:true})).supported;if(signal.aborted||epoch!==streamEpoch)return;transportMode=video?'vp8':'jpeg';needKey=true;
  if(video){decoder=new VideoDecoder({output:frame=>{const meta=metadata.get(frame.timestamp);metadata.delete(frame.timestamp);if(epoch===streamEpoch&&meta)receiveFrame(frame,meta);else frame.close()},error:e=>{if(epoch===streamEpoch){status('视频解码恢复中：'+e.message,true);startStream(true)}}});decoder.configure({codec:'vp8',optimizeForLatency:true});}
  let reader=null,requestedAt=0,buffer=new Uint8Array(0);
  while(epoch===streamEpoch){
   if(!reader){requestedAt=performance.now();const response=await fetch(video?'/api/video':'/api/frames?preview=1&snapshot=1',{signal,cache:'no-store'});if(!response.ok)throw Error('画面连接失败 '+response.status);if(signal.aborted||epoch!==streamEpoch)return;reader=response.body.getReader();}
   const {done,value}=await reader.read();if(signal.aborted||epoch!==streamEpoch)return;
   if(done){if(video||buffer.length)throw Error('画面连接中断');reader=null;await new Promise(resolve=>setTimeout(resolve,Math.max(0,1000/12-(performance.now()-requestedAt))));continue;}
   lastBytesAt=performance.now();receivedBytes+=value.length;const joined=new Uint8Array(buffer.length+value.length);joined.set(buffer);joined.set(value,buffer.length);buffer=joined;bufferedPicture=buffer.length>0;
   while(buffer.length>=12){if(String.fromCharCode(...buffer.subarray(0,4))!=='COCF')throw Error('画面协议错误');const dv=new DataView(buffer.buffer,buffer.byteOffset,buffer.byteLength),hlen=dv.getUint32(4,true),length=dv.getUint32(8,true);if(hlen>65536||length>8*1024*1024)throw Error('画面长度无效');if(buffer.length<12+hlen+length)break;const meta=JSON.parse(new TextDecoder().decode(buffer.subarray(12,12+hlen))),data=buffer.slice(12+hlen,12+hlen+length);buffer=buffer.slice(12+hlen+length);if(meta.type==='heartbeat')continue;if(meta.type==='error')throw Error(meta.error);
    if(video){if(decoder.decodeQueueSize>6){await waitForVideoDecoder(decoder,signal);if(signal.aborted||epoch!==streamEpoch)return;}if(needKey&&!meta.keyframe)continue;needKey=false;metadata.set(meta.timestamp,meta);decoder.decode(new EncodedVideoChunk({type:meta.keyframe?'key':'delta',timestamp:meta.timestamp,data}));}
    else{jpegPending={data,meta};jpegPump(epoch)}
   }bufferedPicture=buffer.length>0;
  }
 }catch(e){if(signal.aborted||epoch!==streamEpoch)return;if(state?.error){engineError(state.error);return}streamRecovering=true;status('画面重新连接中…',true);setTimeout(()=>{if(epoch===streamEpoch)startStream(forceJPEG)},800)}finally{clearInterval(watchdog)}
}
document.addEventListener('visibilitychange',()=>{if(document.hidden)stopStream();else if(state?.frame&&!creating)void startStream()});
window.addEventListener('pagehide',stopStream);
window.addEventListener('pageshow',()=>{if(state?.frame&&!streamAbort&&!creating)void startStream()});

function position(e){const r=renderRect();return {x:(e.clientX-r.left)*1280/r.width,y:(e.clientY-r.top)*720/r.height}}
$('viewport').oncontextmenu=e=>e.preventDefault();
$('viewport').onpointerdown=e=>{if(creating||cameraRecovery||cameraBusy||!frameMeta)return;e.preventDefault();const p=position(e);if(p.x<0||p.x>1280||p.y<0||p.y>720)return;if(!pointers.size)gestureMoved=false;
 const record={...p,startX:p.x,startY:p.y,latest:p,pan:e.button!==0||spaceHeld,episode:state.battle_id,camera:frameMeta.camera_revision,started:performance.now(),native:!!state.original_controls&&!state.frame.ended&&e.button===0&&!spaceHeld&&(overviewMode||p.y>=590)};
 pointers.set(e.pointerId,record);
 if(pointers.size>1){gestureMoved=true;for(const item of pointers.values())if(item.native){item.cancelled=true;clearTimeout(item.downTimer);sendNativePointer(item,'cancel',item.latest)}}
 else if(record.native)sendNativePointer(record,'down',p);
 $('viewport').setPointerCapture(e.pointerId);};
$('viewport').onpointermove=e=>{const previous=pointers.get(e.pointerId);if(!previous)return;const p=position(e);if(previous.native){previous.latest=p;if(Math.hypot(p.x-previous.startX,p.y-previous.startY)>6)previous.moved=true;if(previous.moved)moveNativePointer(previous,p);return}if(pointers.size>=2){if(overviewMode){gestureMoved=true;pointers.set(e.pointerId,{...previous,...p});return}const entries=[...pointers.entries()].slice(0,2),old=entries.map(x=>x[1]);pointers.set(e.pointerId,{...previous,...p});const next=entries.map(([id])=>pointers.get(id));const oldDistance=Math.hypot(old[0].x-old[1].x,old[0].y-old[1].y),newDistance=Math.hypot(next[0].x-next[1].x,next[0].y-next[1].y);const ox=(old[0].x+old[1].x)/2,oy=(old[0].y+old[1].y)/2,nx=(next[0].x+next[1].x)/2,ny=(next[0].y+next[1].y)/2;zoomAt(oldDistance>1?newDistance/oldDistance:1,ox,oy);localView.dx+=nx-ox;localView.dy+=ny-oy;gestureMoved=true;applyPreview();}
 else{if(!gestureMoved&&Math.hypot(p.x-previous.startX,p.y-previous.startY)>6)gestureMoved=true;if(!overviewMode&&(gestureMoved||previous.pan)){localView.dx+=p.x-previous.x;localView.dy+=p.y-previous.y;applyPreview();$('viewport').classList.add('dragging')}pointers.set(e.pointerId,{...previous,...p});}};
function pointerEnd(e,cancel=false){const p=pointers.get(e.pointerId);if(!p)return;pointers.delete(e.pointerId);
 if(p.native){p.ended=true;const u=position(e);p.latest=u;if(cancel)p.cancelled=true;sendNativePointer(p,cancel?'cancel':'up',u);if(!pointers.size)$('viewport').classList.remove('dragging');return}
 if(!pointers.size){$('viewport').classList.remove('dragging');if(!cancel&&!gestureMoved&&!p.pan){const u=position(e),point={x:(u.x-localView.dx)/localView.scale,y:(u.y-localView.dy)/localView.scale};if(state.original_controls){if(state.frame.ended)status('离线战场尚未接入账号主页；请使用“配置下一场”或“创建所选本数战场”。',true);else tapNativePointer(point)}else deploy({screen_x:point.x,screen_y:point.y,camera_revision:frameMeta.camera_revision})}else scheduleCommit(0)}}
$('viewport').onpointerup=e=>pointerEnd(e);$('viewport').onpointercancel=e=>pointerEnd(e,true);
window.addEventListener('blur',()=>{spaceHeld=false;for(const p of pointers.values())if(p.native){p.ended=true;p.cancelled=true;sendNativePointer(p,'cancel',p.latest)}pointers.clear();$('viewport').classList.remove('dragging');scheduleCommit(0)});
window.addEventListener('keydown',e=>{if(/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return;if(e.code==='Space'){e.preventDefault();spaceHeld=true}else if(e.ctrlKey&&(e.key==='+'||e.key==='=')){e.preventDefault();overviewMode=false;zoomAt(1.25);scheduleCommit(0)}else if(e.ctrlKey&&e.key==='-'){e.preventDefault();overviewMode=false;zoomAt(.8);scheduleCommit(0)}else if(e.key.toLowerCase()==='r')cameraChange({op:'fit'})});window.addEventListener('keyup',e=>{if(e.code==='Space')spaceHeld=false});
new ResizeObserver(applyPreview).observe($('viewport'));
$('fit').onclick=()=>cameraChange({op:'fit'});$('zoomin').onclick=()=>{overviewMode=false;zoomAt(1.25);scheduleCommit(0)};$('zoomout').onclick=()=>{overviewMode=false;zoomAt(.8);scheduleCommit(0)};
$('fullscreen').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.querySelector('.viewer').requestFullscreen();
document.addEventListener('fullscreenchange',()=>{$('fullscreen').textContent=document.fullscreenElement?'退出全屏':'全屏';applyPreview()});
$('debugUnit').onchange=()=>{selected=+$('debugUnit').value;show(state)};
$('create').onclick=()=>create();$('play').onclick=()=>{manuallyPaused=playing;startPlayback(!playing)};$('step').onclick=()=>advance(1);$('fast').onclick=()=>advance(120);$('deploy').onclick=()=>{if(['x','y','quantity'].some(id=>!$(id).checkValidity())){status('请输入有效坐标（0—48，步长 0.25）和部署数量（1—20 的整数）。',true);return;}void deploy({x:+$('x').value,y:+$('y').value})};$('export').onclick=()=>{const a=document.createElement('a');a.href='/api/export';a.download='battle-journal.json';a.click()};
$('ability').onclick=()=>{if(!state||Math.floor(selected/1000000)!==28)return;pending.push({kind:'ability',data:selected,x:0,y:0,battle_id:state.battle_id});if(playing)flushInputs();else advance(1)};
setInterval(async()=>{if(creating||pollBusy||!state||document.hidden)return;pollBusy=true;try{show(await api('view-state'))}catch(e){}finally{pollBusy=false}},150);
let metricTime=performance.now(),metricFrames=0,metricBytes=0,metricStep=0;
setInterval(()=>{const now=performance.now(),dt=(now-metricTime)/1000,fps=(presented-metricFrames)/dt,mbps=(receivedBytes-metricBytes)*8/dt/1e6,speed=state?.frame?(state.frame.step-metricStep)*.016/dt:0;$('performance').textContent=playing?`实际显示 ${fps.toFixed(0)} FPS · 接收 ${mbps.toFixed(2)} Mbps · 模拟 ${speed.toFixed(2)}×`:`${transportMode==='vp8'?'低延迟视频':'兼容画面'} · 逐步数据独立保存`;metricTime=now;metricFrames=presented;metricBytes=receivedBytes;metricStep=state?.frame?.step||0;},1000);

let aiReplayIndex=null,activeAIReplay=null;
async function initAIReplays(){
 const response=await fetch('ai-replays/index.json',{cache:'no-store'});if(!response.ok)throw Error('无法读取 AI 对局目录');aiReplayIndex=await response.json();
 $('aiReplay').replaceChildren(...aiReplayIndex.replays.map(r=>new Option(`${r.title} · ${r.recorded_outcome?.stars??"?"}星 ${r.recorded_outcome?.destruction??"?"}%`,r.id)));$('aiReplay').disabled=false;$('watchReplay').disabled=false;
 $('replayInfo').textContent='当前目录展示符合器械／旗帜互斥规则的历史回放；新模型验证集回放将在评估后加入。';
 const id=new URLSearchParams(location.search).get('replay');if(id&&aiReplayIndex.replays.some(r=>r.id===id)){$('aiReplay').value=id;await loadAIReplay(id);}
}
async function loadAIReplay(id){
 if(busy||creating)return;const row=aiReplayIndex?.replays.find(r=>r.id===id);if(!row)return;
 busy=true;creating=true;stopStream();controls();$('watchReplay').disabled=true;$('loading').hidden=false;$('progress').textContent='正在载入模型配兵与阵型…';
 try{
  const response=await fetch(`ai-replays/${encodeURIComponent(id)}.json`,{cache:'no-store'});if(!response.ok)throw Error('对局日志读取失败');const replay=await response.json();
  const result=await api('create',{scenario:replay.scenario,view_only:true});show(result);chosen=replay.scenario;activeAIReplay=replay;resetView();manuallyPaused=false;demo=true;
  $('replayInfo').textContent=`${row.title}（${replay.layout_details?.buildings??"?"}个建筑/墙体对象）；记录：${replay.recorded_outcome?.stars??"?"}星 ${replay.recorded_outcome?.destruction??"?"}%；CPU复演：${replay.verification?.outcome?.stars??"待核对"}星 ${replay.verification?.outcome?.destruction??"?"}%。${replay.verification?.exact_outcome_match?"已核对星数、摧毁率和终局剩余时间一致。":"复演结果单独列出。"}`;
  creating=false;void startStream();await cameraChange({op:'fit'});await startPlayback(true,true);status('正在播放 AI 原始动作；可暂停、单步。再次载入可从头观看。');
 }catch(e){status(e.message,true);void startStream();}finally{busy=false;creating=false;$('loading').hidden=true;$('watchReplay').disabled=false;controls();}
}
$('watchReplay').onclick=()=>loadAIReplay($('aiReplay').value);

async function connect(){
 let attempt=0;
 while(true){
  try{
   const catalog=await api('configuration/townhalls');for(const id of ['townhall','attackTownhall'])$(id).replaceChildren(...catalog.townhalls.map(th=>new Option(`${th} 本`,th)));
   let initial;
   while(true){
    const p=await api('progress');initial=await api('view-state');
    if(!p.active&&(initial.frame||initial.error))break;
    $('loading').hidden=false;$('progress').textContent=p.active?`已等待 ${Math.floor(p.elapsed)} 秒 · ${p.stage}`:'正在读取战场状态…';
    await new Promise(resolve=>setTimeout(resolve,500));
   }
   $('loading').hidden=true;show(initial);if(!initial.frame||initial.error){void initAIReplays().catch(e=>{$('replayInfo').textContent=e.message;});return;}
   const saved=await api('configuration/saved');if(saved.scenario){chosen=saved.scenario;syncTownhall();townhallDirty=+$('townhall').value!==state.townhall||+$('attackTownhall').value!==state.attacker_townhall;controls()}
   void initAIReplays().catch(e=>{$('replayInfo').textContent=e.message;});manuallyPaused=!playing&&state.frame.step>0;if(sessionStorage.getItem('pendingDefenseConfiguration')){await create();return;}void startStream();void cameraChange({op:'fit'});status('默认最广视角。单击部署；点 ＋ / − 查看细节，点最广视角复位。');return;
  }catch(e){
   $('loading').hidden=true;status(e.message+(['request_timeout','connection_lost'].includes(e.code)?' 正在自动重新连接…':''),true);controls();
   if(!['request_timeout','connection_lost'].includes(e.code))return;
   await new Promise(resolve=>setTimeout(resolve,Math.min(5000,1000*2**Math.min(attempt++,3))));
  }
 }
}
window.addEventListener('pageshow',event=>{if(event.persisted&&sessionStorage.getItem('pendingDefenseConfiguration'))location.reload();});
void connect();

function showComputeBackend(value){
 const badge=document.getElementById('computeBackend');
 if(!badge||!value)return;
 badge.textContent=`${value.battle_device==='gpu'?'GPU':'CPU'} 推演 · ${value.rendering_device==='gpu'?'GPU':value.rendering_device==='cpu'?'CPU':'待核验'} 画面`;
 badge.dataset.renderer=value.rendering_backend?.renderer||'';
 badge.title=(value.rendering_backend?.renderer?value.rendering_backend.renderer+'；':'')+(value.battle.fallback_reason==='complete_gpu_battle_backend_unavailable'?'完整 GPU 推演尚未接通，当前使用原版 CPU 引擎':'原版战斗引擎');
}
async function refreshComputeBackend(){
 try{
  const response=await fetch('/api/compute',{cache:'no-store'});
  if(!response.ok)throw new Error('backend unavailable');
  showComputeBackend(await response.json());
 }catch(error){const badge=document.getElementById('computeBackend');if(badge)badge.textContent='计算后端暂不可用';}
}
void refreshComputeBackend();
