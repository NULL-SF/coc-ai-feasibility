'use strict';
(()=>{
 const dialog=$('layoutImportDialog'),kindLabels={preset:'预设',test:'测试',challenge:'挑战',npc:'关卡',other:'其他'};
 let catalog=[],base=null,candidate=null,serial=0,busy=false,committing=false;
 function feedback(text,error=false){$('layoutImportStatus').textContent=text;$('layoutImportStatus').dataset.error=String(error);}
 function controls(){for(const id of ['layoutSearch','layoutKind','layoutChoices','chooseLayoutFile'])$(id).disabled=busy;$('confirmLayoutImport').disabled=busy||!candidate;for(const id of ['closeLayoutImport','cancelLayoutImport'])$(id).disabled=committing;}
 function clear(){candidate=null;$('layoutImportSummary').textContent='';const c=$('layoutPreview'),ctx=c.getContext('2d');ctx.fillStyle='#111b15';ctx.fillRect(0,0,c.width,c.height);controls();}
 function close(){if(committing)return;serial++;busy=false;dialog.close();candidate=null;controls();}
 for(const id of ['closeLayoutImport','cancelLayoutImport'])$(id).onclick=close;
 dialog.addEventListener('cancel',event=>{if(committing){event.preventDefault();return;}serial++;busy=false;candidate=null;});
 function draw(value){const canvas=$('layoutPreview'),ctx=canvas.getContext('2d'),layout=value.scenario.layout,scale=canvas.width/48;ctx.fillStyle='#17291d';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.strokeStyle='#294131';ctx.lineWidth=.5;for(let i=3;i<=47;i++){ctx.beginPath();ctx.moveTo(i*scale,3*scale);ctx.lineTo(i*scale,47*scale);ctx.stroke();ctx.beginPath();ctx.moveTo(3*scale,i*scale);ctx.lineTo(47*scale,i*scale);ctx.stroke();}
  const objects=new Map(value.constraints.objects.map(o=>[o.id,o]));
  for(const group of ['buildings','traps','heroFlags'])for(const o of layout[group]){const meta=objects.get(o.id),w=meta?.width||1,h=meta?.height||1;ctx.fillStyle=group==='traps'?'#e48c77':group==='heroFlags'?'#8dc8e6':o.data===1000010?'#81917d':o.data===1000001?'#e5c786':'#8eb66d';ctx.fillRect(o.x*scale+.5,o.y*scale+.5,w*scale-1,h*scale-1);}
 }
 function summary(s){return `保留 ${s.kept} 个对象的位置 · 补齐 ${s.added} 个 · 调整位置 ${s.moved} 个 · 移除超额/旧对象 ${s.omitted} 个 · 更新等级 ${s.levels_updated} 个${s.modes_adjusted?` · 适配模式 ${s.modes_adjusted} 个`:''}。`;}
 async function preview(payload){const request=++serial;busy=true;clear();feedback('正在读取原始阵型…');try{const value=await api('layout-library/import',{scenario:base,...payload});if(request!==serial||!dialog.open)return;candidate=value;draw(value);$('layoutImportSummary').textContent=summary(value.import_summary);feedback((value.import_summary.warnings?.length?value.import_summary.warnings.join(' ')+' ':'')+value.import_summary.source.name+' · 已保留原阵型数量与等级，点击“设为当前防守阵型”直接保存。');}catch(e){if(request===serial)feedback(e.message,true);}finally{if(request===serial){busy=false;controls();}}}
 function filter(){const query=$('layoutSearch').value.trim().toLowerCase(),kind=$('layoutKind').value,old=$('layoutChoices').value;const list=catalog.filter(e=>(!kind||e.kind===kind)&&(!query||(e.name+' '+e.filename).toLowerCase().includes(query)));$('layoutChoices').replaceChildren(...list.map(e=>new Option(`[${kindLabels[e.kind]}] ${e.name}`,e.id)));$('layoutCount').textContent=`当前防守 ${report.townhall} 本 · ${list.length} / ${catalog.length} 个阵型`;
  $('layoutChoices').selectedIndex=-1;
  serial++;busy=false;clear();feedback(list.length?'选择一个阵型查看预览，或上传 JSON。':'没有匹配的阵型，可以清空搜索或上传 JSON。');
 }
 $('layoutSearch').oninput=$('layoutKind').onchange=filter;
 $('layoutChoices').onchange=()=>{if($('layoutChoices').value)void preview({entry_id:$('layoutChoices').value});};
 $('chooseLayoutFile').onclick=()=>{$('layoutFile').value='';$('layoutFile').click();};
 $('layoutFile').onchange=async()=>{const file=$('layoutFile').files[0];if(!file)return;const request=++serial;busy=false;clear();if(file.size>1500000){feedback('JSON 文件请控制在 1.5 MB 以内。',true);return;}try{const value=JSON.parse(await file.text());if(request!==serial||!dialog.open)return;$('layoutChoices').selectedIndex=-1;await preview({layout:value});}catch(e){if(request===serial)feedback('JSON 读取失败：'+e.message,true);}};
 $('confirmLayoutImport').onclick=async()=>{if(busy||!candidate||pending)return;const result=candidate,text=summary(result.import_summary);committing=true;busy=true;pending=true;controls();updateControls();feedback('正在设为当前防守阵型…');
  try{const saved=await api('configuration/save',{scenario:result.scenario,expected_revision:savedRevision});scenario=saved.scenario;report=result.constraints;savedRevision=saved.revision;initialFingerprint=stable(scenario);sessionStorage.setItem('pendingDefenseConfiguration',String(saved.revision));render();committing=false;close();status('已设为当前防守阵型并保存。返回战斗页后自动载入此阵型；编辑阵型也使用同一配置。'+text);}
  catch(e){feedback('设置防守阵型失败：'+e.message+' 原配置和输入保留，可重试。',true);}
  finally{committing=false;busy=false;pending=false;controls();updateControls();}
 };
 async function open(){if(pending||!scenario||localErrors.length||hallDirty()||dialog.open)return;serial++;busy=true;clear();dialog.showModal();feedback('正在读取阵型库…');$('layoutSearch').value='';$('layoutKind').value='';$('layoutChoices').replaceChildren();$('layoutCount').textContent='';$('layoutImportScope').textContent=`防守 ${report.townhall} 本原始阵型 · 进攻 ${report.attacker_townhall} 本配队保留。预览确认后直接设为当前防守阵型，供布阵编辑和新建战斗使用。`;const request=serial;
  try{const [saved,list]=await Promise.all([prepared(),api('layout-library?townhall='+report.townhall)]);if(request!==serial||!dialog.open)return;base=saved.scenario;catalog=list.entries;busy=false;filter();const first=catalog.find(e=>e.filename===`townhall${report.townhall}.json`)||catalog[0];if(first){$('layoutChoices').value=first.id;await preview({entry_id:first.id});}}
  catch(e){if(request===serial){busy=false;clear();feedback(e.message,true);}}
 }
 $('importLayout').onclick=()=>void open();
 if(new URLSearchParams(location.search).get('import_layout')==='1'){
  const timer=setInterval(()=>{if(pending)return;clearInterval(timer);const url=new URL(location.href);url.searchParams.delete('import_layout');history.replaceState(null,'',url);if(report)void open();},100);
 }
})();
