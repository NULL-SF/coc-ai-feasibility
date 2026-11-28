'use strict';
// Shared HTTP boundary. Never replay a command after an ambiguous failure.
async function requestAPI(path,data){
 const url='/api/'+path,method=data===undefined?'GET':'POST';
 const timeout=['create','editor/create','editor/sync'].includes(path)?150000:15000;
 for(let attempt=0;attempt<2;attempt++){
  let response,body;
  try{
   response=await fetch(url,{method,cache:'no-store',...(data===undefined?{}:{headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}),signal:AbortSignal.timeout(timeout)});
   body=await response.text();
  }catch(cause){
   const timedOut=cause.name==='TimeoutError';
   const error=Error(`${method} ${url} ${timedOut?`等待 ${timeout/1000} 秒后超时`:'连接中断'}。${method==='POST'?'操作可能已在服务器执行，请先核对实际状态。':'请检查服务连接。'}`,{cause});
   error.code=timedOut?'request_timeout':'connection_lost';error.requestPath=path;throw error;
  }
  let value;
  try{value=JSON.parse(body);}catch{
   const error=Error(`${url} 返回了非 JSON 响应（HTTP ${response.status}），请检查端口转发或服务连接。`);
   error.httpStatus=response.status;throw error;
  }
  // This marker is emitted only by the HTTP parser/unsupported-method path,
  // before do_POST/do_GET dispatch. Business errors and timeouts never retry.
  if(attempt===0&&value?.code==='invalid_http_request'&&value?.pre_dispatch===true&&[400,501].includes(response.status))continue;
  if(!response.ok){const error=Error(value.error||`${url}: HTTP ${response.status}`);error.httpStatus=response.status;throw error;}
  return value;
 }
}

// Editor startup is a long native operation. Keep visible progress moving
// independently of HTTP polling; never overlap polls or replay the create.
async function openEditorAPI(data,progress){
 const began=performance.now();let active=true,polling=false,stage='正在准备阵型编辑';
 const stages={starting_android_process:'正在启动编辑器',waiting_for_original_rng_clock:'正在初始化编辑器',
  loading_battle_effects:'正在载入建筑资源',constructing_battle:'正在载入阵型',
  preparing_particle_assets:'正在准备画面',rendering_first_frame:'正在生成编辑画面',
  draining_previous_scene:'正在切换阵型',releasing_original_battle:'正在切换阵型',
  reconstructing_original_gamemode:'正在准备阵型编辑'};
 function show(){const seconds=Math.floor((performance.now()-began)/1000);progress(`${stage} · 已等待 ${seconds} 秒${seconds>=3?'（首次打开需加载画面资源）':''}`);}
 async function poll(){if(polling||!active)return;polling=true;try{const value=await requestAPI('editor/progress');if(active&&value.active)stage=stages[value.stage]||'正在载入编辑画面';}catch(e){if(active)stage='正在等待编辑器响应';}finally{polling=false;}}
 show();const timer=setInterval(()=>{show();void poll();},500);
 try{return await requestAPI('editor/create',data);}finally{active=false;clearInterval(timer);}
}
