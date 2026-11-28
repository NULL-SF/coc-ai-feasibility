'use strict';
let DATA=null;
const fmt=(x,n=2)=>typeof x==='number'&&Number.isFinite(x)?x.toFixed(n):'—';
const pct=x=>typeof x==='number'&&Number.isFinite(x)?(100*x).toFixed(1)+'%':'—';
function architectureName(a,manifest={}){
 const model=manifest.model||manifest,network=model.network_version;
 if(a.architecture==='legacy'&&model.protocol?.deployment_exclusion==='first_successful_flag_or_siege')return 'v2网络（保留官方规则与观测修正）';
 if(model.protocol?.protocol==='coc-unified-attack-v2'||model.protocol?.name==='coc-unified-attack-v2')return '完整 v2（原版编码、融合与自回归三头）';
 if(a.architecture==='v3-parallel-v2'||model.architecture?.frontend_mode==='v2')return 'v2编码与融合＋当前并列三头（从零对照）';
 if(a.owner_field_pooling||model.architecture?.owner_field_pooling)return '并列三头 v3（对象引导字段汇聚，3层全局融合）';
 if(a.joint_object_fusion||model.architecture?.joint_object_fusion)return '并列三头 v3（共享对象联合融合，3层全局融合）';
 if(a.status_separated_pooling||model.architecture?.status_separated_pooling)return '并列三头 v3（完整状态分路，3层融合）';
 if(a.relation_object_pooling||model.architecture?.relation_object_pooling)return '并列三头 v3（共享字段、保留属性分组，3层融合）';
 if(a.owner_detail_gate||model.architecture?.owner_detail_gate)return '并列三头 v3（共享对象调节完整属性，3层融合）';
 if(a.adaptive_candidate_fusion||model.architecture?.adaptive_candidate_fusion)return '并列三头 v3（统一编码＋自适应候选融合，3层）';
 if(a.v2_scene_fusion||model.architecture?.v2_scene_fusion)return '并列三头 v3（统一编码＋简化三层融合，候选身份直通）';
 if(a.attribute_record_mlp||model.architecture?.attribute_record_mlp)return '并列三头 v3（共享属性记录编码＋候选身份直通，3层）';
 if(a.architecture==='v3-parallel-object'||model.architecture?.frontend_mode==='object_core')return (a.candidate_identity_residual||model.architecture?.candidate_identity_residual)?'并列三头 v3（统一对象编码＋候选身份直通，3层）':'并列三头 v3（统一对象编码＋基础直通，独立控制，3层）';
 if(a.architecture==='v3-parallel-compact'||model.architecture?.frontend_mode==='hybrid_compact')return model.architecture?.fusion_scene_token?'并列三头 v3（完整语义编码＋独立控制，3层，无网格）':'并列三头 v3（完整语义编码，3层，无网格）';
 if(model.architecture?.frontend_mode==='hybrid'&&model.architecture?.fusion_scene_token)return '并列三头 v3（基础直通＋完整细节，独立控制，3层，无网格）';
 if(a.architecture==='v3-parallel-hybrid'||model.architecture?.frontend_mode==='hybrid')return '并列三头 v3（基础直通＋完整细节，3层，无网格）';
 if(a.architecture==='v3-parallel-entity'||model.spatial_branch===false||model.architecture?.spatial_branch===false)return '并列三头 v3（实体直融，3层，无网格）';
 if(a.architecture==='v3-parallel-global3'||model.architecture?.pre_fusion_interaction===false)return '并列三头 v3（3层全局融合，无分支预交互）';
 if(network==='set-spatial-v3-parallel-flat'||model.probability_contract==='flat-candidates-uniform-coordinates-v1')return model.head_initialization==='independent-uniform-legal-support-v1'?'并列三头 v3（候选等权，各头均匀初始化）':'并列三头 v3（候选等权）';
 if(network==='set-spatial-v3-parallel')return '并列三头 v3（操作分组）';
 if(a.architecture==='v3-parallel')return '并列三头 v3';
 if(a.architecture==='v3-light')return `统一三头 v3（${a.frontend_sharing==='shared'?'共享属性编码':a.attribute_encoding==='typed'?'属性直编':'轻量递归'}，50×50→${a.spatial_pooling==='weighted'?'加权':''}${a.spatial_grid_size||50}×${a.spatial_grid_size||50}）`;
 return a.architecture==='v3'?'统一三头 v3':a.architecture==='legacy'?'统一三头 v2':(a.architecture||'未知');
}
function inputCacheHits(cache){
 if(!cache)return null;
 if(cache.hits!=null)return cache.hits;
 if(cache.shared)return cache.shared.pack_hits;
 return ['entity','resource','global'].reduce((sum,key)=>sum+(cache[key]?.pack_hits||0),0);
}
function row(table,values,header=false){let tr=document.createElement('tr');for(let v of values){let td=document.createElement(header?'th':'td');td.textContent=v;tr.append(td)}table.append(tr)}
function chart(title,series,{range=null,percent=false,suffix='',log=false,scientific=false}={}){
 const mode=document.querySelector('#smooth').value;series=series.flatMap(s=>{if(!s.training||mode==='raw')return [s];let ema=null;const points=s.points.map(p=>{if(!Number.isFinite(p.y))return {...p,y:null};ema=ema===null?p.y:.1*p.y+.9*ema;return {...p,y:ema}});const smooth={...s,name:s.name+' EMA（0.1）',points};return mode==='ema'?[smooth]:[{...s,name:s.name+' 原始',color:s.color+'55'},smooth]});
 const box=document.createElement('section'),heading=document.createElement('div'),canvas=document.createElement('canvas'),legend=document.createElement('div'),tip=document.createElement('div');heading.textContent=title;canvas.width=960;canvas.height=310;legend.className='legend';tip.className='tooltip';box.append(heading,canvas,legend,tip);document.querySelector('#charts').append(box);
 const axis=document.querySelector('#axis').value, all=series.flatMap(s=>s.points).filter(p=>Number.isFinite(p.y)&&Number.isFinite(p[axis]));
 for(const s of series){let item=document.createElement('span'),swatch=document.createElement('span'),name=document.createElement('span'),value=document.createElement('span');item.className='legend-item';swatch.className='swatch';swatch.style.background=s.color;name.textContent=s.name;value.className='legend-value';let last=s.points.filter(p=>Number.isFinite(p.y)).at(-1);value.textContent=last?(percent?pct(last.y):(scientific||log?last.y.toExponential(2):fmt(last.y)+suffix)):'—';item.append(swatch,name,value);legend.append(item)}
 if(!all.length){tip.textContent='等待该项指标';return}const transform=v=>log?Math.log10(Math.max(1e-10,v)):v,values=all.map(p=>transform(p.y));let lo=range&&!log?range[0]:Math.min(0,...values),hi=range&&!log?range[1]:Math.max(...values);if(log)lo=Math.min(...values);if(range&&!log&&document.querySelector('#scale').value==='auto'){let bottom=Math.min(...values),top=Math.max(...values),span=Math.max(top-bottom,(range[1]-range[0])*.1),mid=(top+bottom)/2;lo=Math.max(range[0],mid-span*.65);hi=Math.min(range[1],mid+span*.65)}if(hi<=lo)hi=lo+1;let xmax=Math.max(1,...all.map(p=>p[axis])),x=v=>70+v/xmax*865,y=v=>265-(transform(v)-lo)/(hi-lo)*240,c=canvas.getContext('2d');c.font='16px system-ui';c.strokeStyle='#ccc';c.strokeRect(70,25,865,240);for(let i=0;i<=4;i++){let v=lo+(hi-lo)*i/4,py=265-i*60;c.strokeStyle='#eee';c.beginPath();c.moveTo(70,py);c.lineTo(935,py);c.stroke();c.fillStyle='#333';c.fillText(log?(10**v).toExponential(1):percent?pct(v):scientific?v.toExponential(1):fmt(v,1)+suffix,1,py+5)}for(let i=0;i<=5;i++){const value=xmax*i/5;c.fillText(value.toFixed(axis==='minutes'?1:0),Math.min(890,70+i*173),288)}c.fillText(({optimizer_step:'实际优化步数',update:'完成采样批次',battles:'累计训练场次',minutes:'累计分钟'})[axis],375,309);
 for(let s of series){let points=s.points.filter(p=>Number.isFinite(p.y)&&Number.isFinite(p[axis]));c.strokeStyle=s.color;c.fillStyle=s.color;c.beginPath();points.forEach((p,i)=>i?c.lineTo(x(p[axis]),y(p.y)):c.moveTo(x(p[axis]),y(p.y)));c.stroke();for(let p of points){c.beginPath();c.arc(x(p[axis]),y(p.y),3,0,7);c.fill()}}
 canvas.onmousemove=e=>{let wanted=((e.offsetX/canvas.clientWidth*960)-70)/865*xmax;tip.textContent=series.map(s=>{let p=s.points.filter(q=>Number.isFinite(q.y)&&Number.isFinite(q[axis]));if(!p.length)return '';let v=p.reduce((a,b)=>Math.abs(a[axis]-wanted)<Math.abs(b[axis]-wanted)?a:b);return s.name+'：'+((log||scientific)?v.y.toExponential(2):percent?pct(v.y):fmt(v.y)+suffix)+' @'+({optimizer_step:'优化步 ',update:'批次 ',battles:'训练场次 ',minutes:'分钟 '})[axis]+fmt(v[axis],axis==='minutes'?1:0)}).filter(Boolean).join(' ｜ ')};
}
function render(){if(!DATA)return;const d=DATA,s=d.status||{},u=d.updates.at(-1)||{},v=d.validations.at(-1)||{},a=d.config||{};
const architecture=architectureName(a,d.manifest),tick=a.tick_unit??1,wait=tick===8?'8、16、32、64、128、256、512、1024、2048 tick':'1..2048 tick';
const model=d.manifest?.model||d.manifest||{},parallel=a.architecture==='v3-parallel'||(model.network_version?.startsWith('set-spatial-v3-parallel')||model.network_version?.startsWith('entity-v3-parallel')),flat=model.network_version==='set-spatial-v3-parallel-flat'||model.probability_contract==='flat-candidates-uniform-coordinates-v1',uniformInit=flat&&model.head_initialization==='independent-uniform-legal-support-v1';
document.querySelector('#architecture-note').textContent=`${architecture}。${parallel?(model.spatial_branch===false?'共享属性编码；实体、手牌和全局信息直接融合；位置通过坐标查询融合结果。':'共享属性编码，50×50细网格汇聚为加权10×10。'):''}${uniformInit?'初始选择头在完整合法候选间等概率；每个候选的数量头在合法数量间等概率，位置头在合法细坐标间等概率。训练后各头可学习不同概率。':flat?'完整候选分数相同时等概率；位置分数相同时各合法细坐标等概率。':''}每个普通战斗 action 执行后推进 ${tick} tick，同类同位置可批量部署，wait 通过数量头选择 ${wait}。无主动结束进攻。固定原版 18.647.5 常驻内容，活动暂缓。`;
document.querySelector('#runtime-note').textContent=`每批 ${(a.groups||4)*(a.group_size||8)} 场、每组 ${a.group_size||8} 场，${a.ppo_epochs||4} 轮优化；${a.workers||32} 个 CPU 模拟进程。逻辑重放窗口 ${a.replay_window||64}${a.replay_batch_limit?'，每卡物理批上限 '+a.replay_batch_limit:''}${a.learner_microbatches?.length?'，各学习卡起始上限 '+a.learner_microbatches.join(' / '):''}${u.replay_microbatch_sizes?.length?'，本批各学习卡实际最大批量 '+u.replay_microbatch_sizes.join(' / '):''}${a.replay_token_budget?'，token 预算 '+a.replay_token_budget+'（超过预算继续切分）':''}。每 ${a.evaluate_every||32} 批检测固定 ${a.evaluation_size||64} 个阵型；奖励 2×星数＋摧毁率/100。训练保留原始曲线和 EMA（α=0.1），验证展示原始检测点。每 5 秒刷新。`;
const states={inference_benchmark:'单卡／四卡推理基准，训练暂挂',sampling:'采样中',updating:'优化中',evaluating:'验证中',running:'运行中',initializing:'初始化',budget_complete:'预算完成',failed:'异常停止',interrupted:'已中断'};
const age=(Date.now()/1000-d.updated_at);document.querySelector('#message').textContent=`${d.alive?'运行中':'进程已结束'} · ${states[s.state]||s.state||'等待'} · 计算 ${(a.precision||"fp32").toUpperCase()} · 最小决策 ${a.tick_unit??1} tick · 实际优化 ${s.completed_optimizer_steps??0}/${s.maximum_optimizer_steps??2048} 步 · 完成 ${s.completed_batches??0}/${s.batch_budget??512} 批 · 已训练 ${u.train_battles||0} 场 · PID ${d.pid}\n数据更新 ${new Date(d.updated_at*1000).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai'})}（北京时间），${Math.round(age)}秒前${d.failure&&['failed','interrupted'].includes(s.state)?' · 错误：'+d.failure.error:''}${age>30?' · 监控数据可能陈旧':''}`;
const t=document.querySelector('#overview');t.replaceChildren();row(t,['架构','推理 / 学习GPU','训练星数','训练三星','训练摧毁率','验证星数','验证三星','验证摧毁率','本批采样秒','本批优化秒','每次优化秒','推理毫秒/动作（摊销）','推理平均批量','候选拒绝'],true);row(t,[architecture,(a.inference_devices||[]).join(',')+' / '+(a.learner_devices||[]).join(','),fmt(u.train_mean_stars,3),pct(u.train_three_star_rate),fmt(u.train_damage,1)+'%',fmt(v.mean_stars,3),pct(v.three_star_rate),fmt(v.mean_damage,1)+'%',u.collection_seconds==null?'约'+fmt(u.estimated_collection_seconds,2):fmt(u.collection_seconds,2),fmt(u.seconds,2),fmt(u.optimizer_step_seconds,3),fmt(u.inference_action_amortized_ms,2),fmt(u.inference_batch_size),u.rejected_commands??'—']);
const points=(rows,f)=>rows.map(r=>({update:r.version,optimizer_step:r.optimizer_step,battles:r.train_battles,minutes:r.elapsed/60,y:f(r)}));const train=(f,smooth=false)=>({name:'训练',training:smooth,color:'#1565c0',points:points(d.updates,f)});const val=f=>({name:'固定集验证',color:'#228b22',points:points(d.validations,f)});document.querySelector('#charts').replaceChildren();
const colors=['#c62828','#1565c0','#ef6c00','#2e7d32'];
chart('训练星数分布（0 / 1 / 2 / 3 星）',[0,1,2,3].map(n=>({name:n+'星',training:true,color:colors[n],points:points(d.updates,r=>r.train_star_rates[n])})),{range:[0,1],percent:true});
chart('验证星数分布（0 / 1 / 2 / 3 星）',[0,1,2,3].map(n=>({name:n+'星',color:colors[n],points:points(d.validations,r=>r.star_rates[n])})),{range:[0,1],percent:true});
chart('训练平均星数',[train(r=>r.train_mean_stars,true)],{range:[0,3]});
chart('验证平均摧毁率',[val(r=>r.mean_damage)],{range:[0,100],suffix:'%'});
chart('验证平均星数',[val(r=>r.mean_stars)],{range:[0,3]});
chart('训练平均摧毁率',[train(r=>r.train_damage,true)],{range:[0,100],suffix:'%'});
chart('训练三星率',[train(r=>r.train_three_star_rate,true)],{range:[0,1],percent:true});
chart('验证三星率',[val(r=>r.three_star_rate)],{range:[0,1],percent:true});
chart('训练终局得分',[train(r=>r.train_score,true)]);chart('组内奖励标准差',[train(r=>r.groups?.reduce((a,g)=>a+g.std,0)/r.groups?.length)]);chart('零方差组比例',[train(r=>r.groups?.filter(g=>g.zero_variance).length/r.groups?.length)],{range:[0,1],percent:true});chart('不同配兵比例',[train(r=>r.unique_plans/r.episodes)],{range:[0,1],percent:true});chart('联合目标损失',[train(r=>r.mean_weighted_loss)]);chart('最大KL',[train(r=>r.maximum_kl)],{scientific:true});chart('梯度范数',[train(r=>r.gradient_norm)]);chart('本批优化耗时',[train(r=>r.seconds)],{suffix:'秒'});chart('采样 / 重放概率误差',[train(r=>r.initial_replay_error)],{scientific:true});chart('实际推理平均批量',[train(r=>r.sampling?.mean_inference_batch)]);chart('每批采样耗时',[train(r=>r.collection_seconds),{name:'历史估算（最长单局）',color:'#999999',points:points(d.updates,r=>r.collection_seconds==null?r.estimated_collection_seconds:null)}],{suffix:'秒'});
chart('采样吞吐（不含优化和验证）',[train(r=>r.collection_bpm),{name:'历史估算',color:'#999999',points:points(d.updates,r=>r.collection_seconds==null?r.estimated_collection_bpm:null)}],{suffix:'场/分钟'});
chart('每次优化更新耗时（本批总耗时÷实际更新数）',[train(r=>r.optimizer_step_seconds)],{suffix:'秒/步'});
chart('每批推理服务总耗时（含输入恢复与输出处理）',[train(r=>r.inference_batch_seconds)],{suffix:'秒'});
chart('每次合批推理服务耗时',[train(r=>r.inference_service_batch_ms)],{suffix:'毫秒/批'});
chart('每动作摊销推理服务耗时（合批总耗时÷动作数）',[train(r=>r.inference_action_amortized_ms)],{suffix:'毫秒/动作'});
chart('推理服务吞吐',[train(r=>r.inference_actions_per_second)],{suffix:'动作/秒'});
chart('本批平均推理批量',[train(r=>r.inference_batch_size)]);
chart('每卡原始输入缓存命中',[0,1,2,3].map((i)=>({name:(a.learner_devices||[])[i]||String(i),color:colors[i],points:points(d.updates,r=>inputCacheHits(r.training_input_cache?.[i]))})));
}
async function refresh(){try{const r=await fetch('unified-training-data/monitor.json?t='+Date.now(),{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);DATA=await r.json();render()}catch(e){document.querySelector('#message').textContent='监控读取失败：'+e.message}}document.querySelector('#smooth').onchange=render;document.querySelector('#axis').onchange=render;document.querySelector('#scale').onchange=render;refresh();setInterval(refresh,5000);
