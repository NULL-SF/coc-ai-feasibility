'use strict';
const $=id=>document.getElementById(id);
let scenario=null,report=null,pending=false,openingEditor=false,compositionDirty=false,sourceBattleId=null,savedRevision=0,initialFingerprint='',allowLeave=false,discardAction=null,activeTab='army',localErrors=[];
const cn={'Barbarian':'野蛮人','Archer':'弓箭手','Goblin':'哥布林','Giant':'巨人','Wall Breaker':'炸弹人','Balloon':'气球','Wizard':'法师','Healer':'天使','Dragon':'飞龙','P.E.K.K.A':'皮卡超人','Baby Dragon':'飞龙宝宝','Miner':'掘地矿工','Electro Dragon':'雷电飞龙','Yeti':'大雪怪','Dragon Rider':'龙骑士','Electro Titan':'雷电泰坦','Root Rider':'根蔓骑士','Minion':'亡灵','Hog Rider':'野猪骑士','Valkyrie':'瓦基丽武神','Golem':'戈仑石人','Witch':'女巫','Lava Hound':'熔岩猎犬','Bowler':'巨石投手','Ice Golem':'戈仑冰人','Headhunter':'英雄猎手','Barbarian King':'野蛮人之王','Archer Queen':'弓箭女皇','Grand Warden':'大守护者','Royal Champion':'飞盾战神','Minion Prince':'亡灵王子','Dragon Duke':'巨龙公爵','Lightning':'雷电法术','Healing':'治疗法术','Rage':'狂暴法术','Jump':'弹跳法术','Freeze':'冰冻法术','Poison':'毒药法术','Earthquake':'地震法术','Haste':'急速法术','Clone':'镜像法术','Invisibility':'隐形法术','Recall':'召回法术'};
const nameOf=o=>cn[o.name]||o.name;
const stable=value=>JSON.stringify(value,(_,v)=>v&&typeof v==='object'&&!Array.isArray(v)?Object.fromEntries(Object.keys(v).sort().map(k=>[k,v[k]])):v);
const hallDirty=()=>!!report&&(+$('townhall').value!==report.townhall||+$('attackTownhall').value!==report.attacker_townhall);
const draftDirty=()=>compositionDirty||hallDirty()||!!scenario&&stable(scenario)!==initialFingerprint;
async function api(path,data){return requestAPI(path,data)}
function status(text,error=false){$('status').textContent=text;$('status').dataset.error=String(error);}
function guardDiscard(action){if(!draftDirty()){void action();return;}discardAction=action;$('discardDialog').showModal();}
$('keepDraft').onclick=()=>{$('discardDialog').close();discardAction=null;};
$('confirmDiscard').onclick=()=>{const action=discardAction;discardAction=null;$('discardDialog').close();if(action)void action();};
$('discardDialog').addEventListener('cancel',()=>discardAction=null);
$('backBattle').onclick=e=>{e.preventDefault();guardDiscard(()=>{allowLeave=true;location.href='original.html';});};
window.addEventListener('beforeunload',e=>{if(!allowLeave&&draftDirty()){e.preventDefault();e.returnValue='';}});
function el(tag,className,text){const n=document.createElement(tag);if(className)n.className=className;if(text!==undefined)n.textContent=text;return n;}
function empty(target,text){const box=$(target);if(!box.children.length)box.append(el('div','empty-state',text));}
function levelInput(value,max,attributes,label,min=1){const input=el('input','level-input');input.type='number';input.min=String(min);input.max=String(max);input.step='1';input.value=String(value);input.required=true;input.setAttribute('aria-label',label);for(const [key,v] of Object.entries(attributes))input.dataset[key]=v;return input;}
function inventoryLevel(group,data){const row=group==='army'||group==='spells'?scenario[group].find(i=>i.data===data):scenario[group].alliance_units.find(i=>i.id===data);return row?(row.level??row.lvl+1):null;}
function itemCard(option,count,group){
 const box=el('div','unit');box.dataset.group=group;box.dataset.search=(nameOf(option)+' '+option.name).toLowerCase();
 const top=el('div','unit-top'),levelLabel=el('label','level','等级 ');levelLabel.append(levelInput(inventoryLevel(group,option.data)??option.min_level??1,option.level,{levelGroup:group,data:option.data},`${group} ${option.name} 等级`,option.min_level||1));top.append(el('span','unit-mark',nameOf(option).slice(0,1)),levelLabel);
 box.append(top,el('div','unit-name',nameOf(option)),el('div','unit-sub',`${option.space} 容量 / 个${option.siege?' · 攻城器械':''}`));
 const control=el('div','quantity-control'),minus=el('button','', '−'),plus=el('button','', '+'),input=el('input');
 const opts=report.full_configuration,cap=group==='defender'?opts.defender_capacities:opts.capacities;
 const capacity=option.siege?cap[group==='army'?'own_siege':'siege']:cap[group==='army'||group==='spells'?group:Math.floor(option.data/1000000)===26?'donated_spells':'troops'];
 input.type='number';input.min='0';input.max=String(Math.min(1000,Math.floor(capacity/Math.max(1,option.space))));input.step='1';input.required=true;input.value=count;input.dataset.group=group;input.dataset.data=option.data;input.setAttribute('aria-label',`${group} ${option.name}`);
 minus.type=plus.type='button';minus.setAttribute('aria-label',`减少 ${option.name}`);plus.setAttribute('aria-label',`增加 ${option.name}`);
 for(const [button,delta] of [[minus,-1],[plus,1]])button.onclick=()=>{const value=Number(input.value)||0;input.value=String(Math.max(0,Math.min(+input.max,Math.trunc(value)+delta)));input.dispatchEvent(new Event('input',{bubbles:true}));};
 control.append(minus,input,plus);box.append(control);return box;
}
function heroCard(h,side,assigned){
 const box=el('div','unit');box.dataset.side=side;box.dataset.search=(nameOf(h)+' '+h.name).toLowerCase();
 const label=el('label','hero-heading'),input=el('input');input.type='checkbox';input.dataset.hero=side;input.dataset.data=h.data;
 input.checked=side==='attacker'?scenario.heroes.some(i=>i.data===h.data):assigned.includes(h.data);
 const current=side==='attacker'?scenario.heroes.find(o=>o.data===h.data)?.level:scenario.defender.hero_upgrade.find(o=>o.id===h.data)?.cnt+1;
 const text=el('span','hero-name',nameOf(h));text.append(el('small','',`最高可选 Lv.${h.level}`));label.append(el('span','unit-mark',nameOf(h).slice(0,1)),text,input);box.append(label);const heroLevel=el('label','level-control','等级 ');heroLevel.append(levelInput(current||1,Math.max(h.level,current||1),{heroLevel:side,data:h.data},`${side} ${h.name} 等级`));box.append(heroLevel);
 if(side==='attacker'){
  const petRow=el('label','level-control','宠物 '),pet=el('select');pet.dataset.pet=h.data;pet.setAttribute('aria-label',`${h.name} 宠物`);pet.append(new Option('不携带',0),...(report.full_configuration.pets||[]).map(p=>new Option(nameOf(p),p.data)));
  const pairs=scenario.attacker.pets||[],bindings=new Map();for(let i=0;i<pairs.length;i+=2)bindings.set(pairs[i],pairs[i+1]);pet.value=String(bindings.get(h.data)||0);
  const petLevels=new Map((scenario.attacker.pet_upgrades||[]).map(p=>[p.id,p.cnt+1])),petOption=()=>report.full_configuration.pets.find(p=>p.data===+pet.value);
  const petLevel=levelInput(petLevels.get(+pet.value)||1,petOption()?.level||1,{petLevel:h.data},`${h.name} 宠物等级`);pet.onchange=()=>{petLevel.max=petOption()?.level||1;petLevel.value=petLevels.get(+pet.value)||1;markDirty();};petRow.append(pet,petLevel);if(report.full_configuration.pets?.length)box.append(petRow);
  if(h.has_alt_mode){const row=el('label','level-control','战斗模式 '),mode=el('select');mode.dataset.heroMode=h.data;mode.setAttribute('aria-label',`${h.name} 战斗模式`);mode.append(new Option('地面',0),new Option('空中',1));mode.value=String((scenario.attacker.hero_modes||[]).find(r=>r.id===h.data)?.cnt||0);row.append(mode);box.append(row);}
  const equipped=scenario.attacker.character_item_equipped_characters||[],slots=scenario.attacker.character_item_equipped_slots||[],order=new Map();for(let i=0;i<slots.length;i+=2)order.set(slots[i],slots[i+1]);
  const ids=[];for(let i=0;i<equipped.length;i+=2)if(equipped[i+1]===h.data)ids.push(equipped[i]);ids.sort((a,b)=>(order.get(a)||0)-(order.get(b)||0));
  const levels=scenario.attacker.character_item_upgrades||[],byLevel=new Map();for(let i=0;i<levels.length;i+=2)byLevel.set(levels[i],levels[i+1]+1);
  const controls=el('div','equipment');for(let slot=0;slot<2;slot++){const row=el('label','',`装备 ${slot+1}`),select=el('select');select.dataset.equipment=h.data;select.setAttribute('aria-label',`${h.name} 装备 ${slot+1}`);select.replaceChildren(...h.equipment.map(e=>new Option(nameOf(e),e.data)));select.value=String(ids[slot]??h.equipment[slot]?.data);const option=h.equipment.find(e=>e.data===+select.value),level=levelInput(byLevel.get(+select.value)||1,option?.level||1,{equipmentLevel:h.data,slot},`${h.name} 装备 ${slot+1} 等级`);select.onchange=()=>{const e=h.equipment.find(e=>e.data===+select.value);level.max=e?.level||1;level.value=byLevel.get(+select.value)||1;markDirty();};row.append(select,level);controls.append(row);}box.append(controls);
 }
 return box;
}
function renderComposition(){
 compositionDirty=false;const opts=report.full_configuration;
 $('capacity').textContent=`进攻 ${report.attacker_townhall} 本 · 防守 ${report.townhall} 本\n保留实际输入等级`;
 $('heroCapacity').textContent=`最多 ${opts.hero_slots} 位出战英雄`;$('defenseHeroCapacity').textContent=`已有 ${scenario.layout.heroFlags.length} 个驻守位置，上限 ${opts.defender_hero_slots} 位`;
 for(const [group,target] of [['army','armyChoices'],['spells','spellChoices']]){ $(target).replaceChildren(...opts[group].map(o=>itemCard(o,scenario[group].find(i=>i.data===o.data)?.count||0,group)));empty(target,'当前进攻档位尚未解锁此类单位。');}
 for(const [side,target] of [['attacker','attackReinforcements'],['defender','defenseReinforcements']]){const options=(side==='attacker'?opts.reinforcements:opts.defender_reinforcements).filter(o=>side==='attacker'||(!o.siege&&Math.floor(o.data/1000000)!==26));$(target).replaceChildren(...options.map(o=>itemCard(o,(scenario[side].alliance_units||[]).find(i=>i.id===o.data)?.cnt||0,side)));empty(target,'当前档位尚未解锁可配置的城堡援军。');}
 const assigned=scenario.layout.heroFlags.map(f=>f.m_defendingHero_0);
 for(const [side,target,heroes] of [['attacker','heroChoices',opts.heroes],['defender','defendingHeroes',opts.defending_heroes]]){$(target).replaceChildren(...heroes.map(h=>heroCard(h,side,assigned)));empty(target,`当前${side==='attacker'?'进攻':'防守'}档位尚未解锁英雄。`);}
 $('guardianRow').hidden=!opts.guardians.length;$('guardian').replaceChildren(...opts.guardians.map(g=>new Option(`${nameOf(g)} · Lv.${g.level}`,g.data)));if(opts.guardians.length)$('guardian').value=scenario.layout.buildings.find(b=>b.data===1000001).m_currentGuardians_0;
 const guardian=opts.guardians.find(g=>g.data===+$('guardian').value);$('guardianLevel').max=guardian?.level||1;$('guardianLevel').value=(scenario.layout.guardian_manager?.m_pGuardians?.find(g=>g.m_pGuardian===+$('guardian').value)?.m_pGuardianUpgradeLevel??0)+1;
 $('attackCastleLevel').max=opts.attacker_castle_max;$('attackCastleLevel').value=opts.attacker_castle_level;
 updateUsage();filterCards();
}
function updateUsage(){
 if(!report?.full_configuration)return;const opts=report.full_configuration,cap=opts.capacities,used={army:0,spells:0,attacker:0,defender:0,ownSiege:0,donatedSiege:0,donatedSpells:0},chips=[];localErrors=[];
 for(const group of ['army','spells','attacker','defender'])for(const input of document.querySelectorAll(`input[data-group="${group}"]`)){
  const option=(group==='army'||group==='spells'?opts[group]:group==='defender'?opts.defender_reinforcements:opts.reinforcements).find(o=>o.data===+input.dataset.data);if(!option)continue;
  const value=Number(input.value);if(!input.checkValidity()||!Number.isInteger(value))localErrors.push(`${nameOf(option)}：数量须为 0—${input.max} 的整数。`);
  const count=Number.isFinite(value)&&value>0?value:0,key=group==='attacker'&&Math.floor(option.data/1000000)===26?'donatedSpells':option.siege?(group==='army'?'ownSiege':'donatedSiege'):group;used[key]+=count*option.space;
  const card=input.closest('.unit');card.classList.toggle('selected',count>0);
  const buttons=card.querySelectorAll('.quantity-control button');buttons[0].dataset.limit=String(count<=0);buttons[1].dataset.limit=String(count>=+input.max);
  if(count)chips.push({text:`${nameOf(option)} × ${count}`,side:group==='defender'?'defense':'attack',label:{army:'部队',spells:'法术',attacker:'进攻援军',defender:'防守援军'}[group]});
 }
 for(const [side,heroes,limit] of [['attacker',opts.heroes,opts.hero_slots],['defender',opts.defending_heroes,opts.defender_hero_slots]]){
 const checked=[...document.querySelectorAll(`input[data-hero="${side}"]:checked`)];if(checked.length>limit)localErrors.push(`英雄已选 ${checked.length} 位，上限 ${limit} 位。`);if(side==='defender'&&checked.length>scenario.layout.heroFlags.length)localErrors.push('驻守英雄数量不能超过当前已有的英雄旗帜位置。');
  for(const input of document.querySelectorAll(`input[data-hero="${side}"]`)){const card=input.closest('.unit');card.classList.toggle('selected',input.checked);if(!input.checked)continue;const h=heroes.find(o=>o.data===+input.dataset.data);chips.push({text:`${nameOf(h)} · Lv.${document.querySelector(`input[data-hero-level="${side}"][data-data="${h.data}"]`).value}`,side:side==='defender'?'defense':'attack',label:side==='defender'?'驻守':'英雄'});
   if(side==='attacker'){const values=[...card.querySelectorAll('select[data-equipment]')].map(s=>s.value);if(values.length!==2||values.some(v=>!v)||values[0]===values[1])localErrors.push(`${nameOf(h)}：请选择两件不同的兼容装备。`);}
  }
 }
 const selectedPets=[...document.querySelectorAll('select[data-pet]')].filter(p=>p.closest('.unit').querySelector('input[data-hero]').checked&&+p.value).map(p=>+p.value);if(new Set(selectedPets).size!==selectedPets.length)localErrors.push('每只宠物只能绑定一位出战英雄。');
 const superKinds=(opts.army||[]).filter(o=>o.super_troop&&+document.querySelector(`input[data-group="army"][data-data="${o.data}"]`)?.value>0).length;if(superKinds>(opts.super_troop_limit||0))localErrors.push(`超级部队最多同时选择 ${opts.super_troop_limit} 种。`);
 if(used.ownSiege+used.donatedSiege>1)localErrors.push('自有与援军攻城器械合计最多选择一台。');
 const deploymentText=used.ownSiege+used.donatedSiege?'已选器械：战斗中可选器械或援军旗帜，成功部署其一后锁定。':used.attacker?'未选攻城器械：援军通过旗帜部署。':'未选援军兵：不提供援军旗帜。';
 const meters=[['部队人口',used.army,cap.army],['法术容量',used.spells,cap.spells],['进攻援军',used.attacker,cap.troops],['援军法术',used.donatedSpells,cap.donated_spells],['自备器械',used.ownSiege,cap.own_siege],['援赠器械',used.donatedSiege,cap.siege],['防守援军',used.defender,opts.defender_capacities.troops]];
 $('meters').replaceChildren(...meters.map(([label,value,max])=>{const box=el('div','meter'+(value>max?' over':'')),head=el('div','meter-label');head.append(el('span','',label),el('strong','',`${value} / ${max}`));const track=el('div','meter-track'),fill=el('div','meter-fill');fill.style.setProperty('--fill',`${Math.min(100,max?value/max*100:0)}%`);track.append(fill);box.append(head,track);box.setAttribute('role','progressbar');box.setAttribute('aria-label',label);box.setAttribute('aria-valuemin','0');box.setAttribute('aria-valuemax',max);box.setAttribute('aria-valuenow',value);if(value>max)localErrors.push(`${label}占用 ${value}，上限 ${max}。`);return box;}));
 $('usage').textContent=deploymentText+' '+meters.map(([label,value,max])=>`${label} ${value}/${max}`).join(' · ');
 $('rosterChips').replaceChildren(...chips.map(item=>{const chip=el('span','roster-chip '+item.side);chip.append(el('small','',item.label),document.createTextNode(item.text));return chip;}));if(!chips.length)$('rosterChips').append(el('span','muted','尚未选择单位。'));
 $('rosterCount').textContent=`${chips.length} 项`;
 if(![...document.querySelectorAll('input[data-group="army"]')].some(input=>+input.value>0))localErrors.push('至少选择一个进攻部队。');
 if(!$('aimRow').hidden&&(!$('aim').checkValidity()||$('aim').value===''))localErrors.push('朝向必须符合允许范围和旋转步长。');
 for(const input of document.querySelectorAll('.level-input,input[data-building-level],#guardianLevel,#attackCastleLevel')){if(!input.disabled&&!input.closest('[hidden]')&&(!input.checkValidity()||input.value===''))localErrors.push(`${input.getAttribute('aria-label')||'等级'}：须在 ${input.min}—${input.max} 范围内。`);}
 $('compositionStatus').dataset.error=String(localErrors.length>0);$('compositionStatus').textContent=localErrors.length?localErrors.slice(0,4).join('\n'):'容量检查通过。保存后，新战斗会使用这份配置。';
}
function filterCards(){const query=$('unitSearch').value.trim().toLowerCase(),selected=$('selectedOnly').checked;let count=0,total=0;const panel=$('panel-'+activeTab);for(const card of panel.querySelectorAll('.unit')){total++;card.hidden=!!(query&&!card.dataset.search.includes(query)||selected&&!card.classList.contains('selected'));if(!card.hidden)count++;}let message=panel.querySelector('.no-results');if(!message){message=el('p','no-results','没有符合条件的单位。试试清空搜索或关闭“只看已选”。');panel.append(message);}message.hidden=count>0||total===0;$('resultCount').textContent=total?`${count} / ${total} 项`:'';}
const titles={army:'部队与法术',heroes:'英雄、装备与宠物',reinforcements:'进攻援军',defense:'防守配置'};
function tabForHash(){return {attackArmy:'army',attackSpells:'army',heroChoices:'heroes',attackReinforcements:'reinforcements',defenseCastle:'defense',defendingHeroes:'defense'}[location.hash.slice(1)]||'army';}
function selectTab(tab,writeHash=true){if(!titles[tab])return;const changed=activeTab!==tab;activeTab=tab;for(const button of document.querySelectorAll('[data-tab]')){const selected=button.dataset.tab===tab;button.setAttribute('aria-selected',selected);button.tabIndex=selected?0:-1;}for(const panel of document.querySelectorAll('[role="tabpanel"]'))panel.hidden=panel.id!=='panel-'+tab;$('panelTitle').textContent=titles[tab];if(changed){$('unitSearch').value='';$('selectedOnly').checked=false;}if(writeHash){const anchors={army:'attackArmy',heroes:'heroChoices',reinforcements:'attackReinforcements',defense:'defenseCastle'};history.replaceState(null,'','#'+anchors[tab]);}filterCards();}
for(const button of document.querySelectorAll('[data-tab]'))button.onclick=()=>selectTab(button.dataset.tab);
document.querySelector('.tabs').onkeydown=e=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;const tabs=[...document.querySelectorAll('[data-tab]')],i=tabs.findIndex(t=>t.dataset.tab===activeTab);const next=e.key==='Home'?0:e.key==='End'?tabs.length-1:(i+(e.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;e.preventDefault();selectTab(tabs[next].dataset.tab);tabs[next].focus();};
window.addEventListener('hashchange',()=>selectTab(tabForHash(),false));$('unitSearch').oninput=$('selectedOnly').onchange=filterCards;
function object(){return report?.objects.find(o=>o.id===+$('object').value);}
function selectedObject(){const o=object();if(!o)return;const raw=scenario.layout[o.group].find(x=>x.id===o.id);$('objectLevel').textContent=`当前 Lv.${o.level} · 最高可选 Lv.${o.max_level}`;$('buildingLevel').min=raw.lvl===-1?'0':'1';$('buildingLevel').max=Math.max(o.max_level,o.level);$('buildingLevel').value=raw.lvl+1;$('buildingAmmoRow').hidden=raw.ammo===undefined;$('buildingAmmo').value=raw.ammo??0;$('buildingAmmo').max=o.ammo_capacity||0;$('buildingWeaponRow').hidden=raw.wp_lvl===undefined||!o.max_weapon_level;$('buildingWeapon').value=(raw.wp_lvl??0)+1;$('buildingWeapon').max=o.max_weapon_level||1;$('buildingMiniRow').hidden=raw.minilvl===undefined;$('buildingMini').value=(raw.minilvl??0)+1;$('buildingMini').max=o.max_mini_level||1;$('modeRow').hidden=!o.mode_field;const labels=o.data===1000021?['仅地面','地面与空中']:o.data===1000027?['单目标','多目标']:o.data===1000079?['远程','速射']:['地面','空中'];for(let i=0;i<2;i++)$('mode').options[i].textContent=labels[i];$('mode').value=String(!!raw[o.mode_field]);$('aimRow').hidden=!o.aim_step;$('aim').value=raw.aim_angle||0;$('aim').step=o.aim_step||45;$('aim').max=360-(o.aim_step||45);}
for(const [id,field,offset] of [['buildingLevel','lvl',1],['buildingAmmo','ammo',0],['buildingWeapon','wp_lvl',1],['buildingMini','minilvl',1]])$(id).oninput=()=>{const o=object();if(o&&$(id).checkValidity()&&$(id).value!==''){scenario.layout[o.group].find(x=>x.id===o.id)[field]=+$(id).value-offset;}markDirty();};
function render(){const selected=$('object').value;for(const id of ['townhall','attackTownhall'])$(id).replaceChildren(...report.full_configuration.supported_townhalls.map(th=>new Option(`${th} 本`,th)));$('townhall').value=report.townhall;$('attackTownhall').value=report.attacker_townhall;$('scope').textContent=`${report.attacker_townhall} 本进攻 / ${report.townhall} 本防守`;$('object').replaceChildren(...report.objects.map(o=>new Option(`${nameOf(o)} · Lv.${o.level}`,o.id)));if(report.objects.some(o=>o.id===+selected))$('object').value=selected;selectedObject();renderComposition();$('scenario').value=JSON.stringify(scenario,null,2);$('issues').textContent=report.issues.length?report.issues.map(i=>i.path+'：'+i.message).join('\n'):'当前已接入的配置约束检查通过。'+(report.advisories?.length?'\n来源提示：'+report.advisories.join('；'):'');const url=new URL(location.href);url.searchParams.set('townhall',report.townhall);url.searchParams.set('attacker_townhall',report.attacker_townhall);history.replaceState(null,'',url);selectTab(tabForHash(),false);}
function updateControls(){
 const unavailable=pending||!scenario||!report,changedHall=hallDirty();for(const control of document.querySelectorAll('button,input,select,textarea'))if(!control.closest('dialog'))control.disabled=unavailable;
 $('reload').disabled=pending;for(const t of document.querySelectorAll('[data-tab]'))t.disabled=!report;
 if(!unavailable){
  $('attackTownhall').disabled=$('townhall').disabled=localErrors.length>0;
  for(const control of document.querySelectorAll('[role="tabpanel"] button,[role="tabpanel"] input,[role="tabpanel"] select'))control.disabled=changedHall||pending;
  for(const select of document.querySelectorAll('select[data-equipment],select[data-pet],select[data-hero-mode],input[data-pet-level]'))select.disabled=changedHall||!select.closest('.unit').querySelector('input[data-hero]').checked;
  for(const button of document.querySelectorAll('.quantity-control button'))button.disabled=changedHall||button.dataset.limit==='true';
  $('saveConfiguration').disabled=changedHall||!draftDirty()||localErrors.length>0||!report.known_bounds_passed;
  $('openEditor').disabled=changedHall||localErrors.length>0||!report.known_bounds_passed;
  $('download').disabled=draftDirty();
  $('importLayout').disabled=changedHall||localErrors.length>0;
  $('random').disabled=changedHall||localErrors.length>0;
  $('buildingLevel').disabled=changedHall||object()?.data===1000001;
 }
 $('discardComposition').hidden=!draftDirty();$('discardComposition').disabled=pending;
 $('draftBadge').textContent=pending?'处理中…':draftDirty()?'未保存':scenario?'已保存':'读取配置中';$('draftBadge').dataset.dirty=String(draftDirty());
 $('hallHint').textContent='本数决定合法上限；等级按输入保留。切换防守本数会载入原始预设。';
}
function markDirty(){compositionDirty=true;updateUsage();updateControls();filterCards();}
for(const id of ['armyChoices','spellChoices','heroChoices','defendingHeroes','attackReinforcements','defenseReinforcements','guardianRow','attackCastleRow'])$(id).addEventListener('input',markDirty);
$('discardComposition').onclick=()=>void initialize(true);
$('object').onchange=()=>{selectedObject();updateUsage();updateControls();};
$('attackTownhall').onchange=$('townhall').onchange=()=>void change({op:'input_configuration',defender_townhall:+$('townhall').value,attacker_townhall:+$('attackTownhall').value});
function selection(){const value={};for(const group of ['army','spells','attacker','defender'])value[group==='attacker'?'attacker_reinforcements':group==='defender'?'defender_reinforcements':group]=[...document.querySelectorAll(`input[data-group="${group}"]`)].filter(input=>+input.value>0).map(input=>{const level=+document.querySelector(`input[data-level-group="${group}"][data-data="${input.dataset.data}"]`).value;return group==='army'||group==='spells'?{data:+input.dataset.data,count:+input.value,level}:{id:+input.dataset.data,cnt:+input.value,lvl:level-1};});
 for(const side of ['attacker','defender']){const rows=[...document.querySelectorAll(`input[data-hero="${side}"]:checked`)].map(input=>({data:+input.dataset.data,count:1,level:+document.querySelector(`input[data-hero-level="${side}"][data-data="${input.dataset.data}"]`).value}));value[side==='attacker'?'heroes':'defending_heroes']=rows;}
 value.pets=[];value.pet_bindings=[];value.hero_modes=[];for(const hero of value.heroes){const pet=document.querySelector(`select[data-pet="${hero.data}"]`);if(pet&&+pet.value){value.pets.push({data:+pet.value,level:+document.querySelector(`input[data-pet-level="${hero.data}"]`).value,count:1});value.pet_bindings.push({hero:hero.data,pet:+pet.value});}const mode=document.querySelector(`select[data-hero-mode="${hero.data}"]`);if(mode)value.hero_modes.push({id:hero.data,cnt:+mode.value});}
 value.equipment={};for(const hero of value.heroes)value.equipment[hero.data]=[...document.querySelectorAll(`select[data-equipment="${hero.data}"]`)].map((input,slot)=>({data:+input.value,level:+document.querySelector(`input[data-equipment-level="${hero.data}"][data-slot="${slot}"]`).value}));if(report.full_configuration.guardians.length&&$('guardian').value){value.guardian=+$('guardian').value;value.guardian_level=+$('guardianLevel').value;}value.attacker_castle_level=+$('attackCastleLevel').value;return value;}
async function prepared(){return api('configuration/edit',{scenario,operation:{op:'input_configuration',selection:selection()}});}
async function change(operation){if(pending||!scenario||!report||localErrors.length)return;pending=true;updateControls();try{const current=await prepared();const result=await api('configuration/edit',{scenario:current.scenario,operation});scenario=result.scenario;report=result.constraints;render();status('配置已修改，点击“保存配置”即可。');}catch(e){$('townhall').value=report.townhall;$('attackTownhall').value=report.attacker_townhall;status(e.message,true);}finally{pending=false;updateControls();}}
$('mode').onchange=()=>{const o=object();if(o?.mode_field){scenario.layout[o.group].find(x=>x.id===o.id)[o.mode_field]=$('mode').value==='true';updateUsage();updateControls();}};
$('aim').oninput=()=>{const o=object();if(o&&$('aim').value!==''&&$('aim').checkValidity())scenario.layout[o.group].find(x=>x.id===o.id).aim_angle=+$('aim').value;updateUsage();updateControls();};
$('random').onclick=()=>{if(!$('seed').checkValidity()||$('seed').value===''){status('随机种子须为 0—2147483647 的整数。',true);return;}void change({op:'randomize',seed:+$('seed').value});};
async function saveConfiguration(){if(pending||hallDirty()||localErrors.length||!report?.known_bounds_passed)return null;if(!draftDirty())return {scenario,revision:savedRevision};pending=true;updateControls();status('正在保存配置…');try{const result=await prepared();const saved=await api('configuration/save',{scenario:result.scenario,expected_revision:savedRevision});scenario=saved.scenario;report=result.constraints;savedRevision=saved.revision;initialFingerprint=stable(scenario);render();status('配置已保存。');return saved;}catch(e){status('保存失败：'+e.message,true);return null;}finally{pending=false;updateControls();}}
$('saveConfiguration').onclick=()=>void saveConfiguration();
$('openEditor').onclick=async()=>{if(openingEditor||pending)return;openingEditor=true;try{const saved=await saveConfiguration();if(!saved)return;pending=true;updateControls();const loaded=await openEditorAPI({scenario:saved.scenario,expected_battle_id:sourceBattleId,expected_configuration_revision:saved.revision,check_defense_bounds:true,view_only:true},text=>status(text));allowLeave=true;location.href=`editor.html?session=${encodeURIComponent(loaded.battle_id)}`;}catch(e){status('打开阵型编辑失败：'+e.message,true);}finally{openingEditor=false;pending=false;updateControls();}};
$('download').onclick=()=>{if(!scenario||compositionDirty||hallDirty())return;const url=URL.createObjectURL(new Blob([JSON.stringify(scenario,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=`attack${report.attacker_townhall}-defense${report.townhall}-configuration.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
async function initialize(readCurrent=false){if(pending)return;pending=true;updateControls();try{
 const params=readCurrent?new URLSearchParams():new URLSearchParams(location.search),fromEditor=params.get('source')==='editor',requestedTH=params.get('townhall'),requestedAttack=params.get('attacker_townhall');
 for(const [value,label] of [[requestedTH,'防守'],[requestedAttack,'进攻']])if(value!==null&&(!/^[1-9]\d*$/.test(value)||!Number.isSafeInteger(+value)))throw Error(`无效的${label}本数参数`);
 let saved=await api('configuration/saved');if(fromEditor){const session=params.get('session')||(await api('editor/state')).battle_id;await api('editor/sync',{battle_id:session});saved=await api('configuration/saved');}let source=saved,id=null,consistent=false;for(let attempt=0;attempt<2;attempt++){const before=await api('view-state');const after=await api('view-state');if(before.battle_id===after.battle_id){id=after.battle_id??null;consistent=true;break;}}if(!consistent)throw Error('当前战场正在切换，请稍后重新读取。');if(!source?.scenario)throw Error('配置尚未就绪，请稍后重新读取。');
 const currentTH=source.scenario.layout.buildings.find(b=>b.data===1000001).lvl+1;let nextScenario,nextReport;
 const result=await api('configuration/edit',{scenario:source.scenario,operation:{op:'input_configuration',...(requestedTH===null?{}:{defender_townhall:+requestedTH}),...(requestedAttack===null?{}:{attacker_townhall:+requestedAttack})}});nextScenario=result.scenario;nextReport=result.constraints;
 if(!nextReport.full_configuration)throw Error('当前场景不具备等级配置目录。');scenario=nextScenario;report=nextReport;sourceBattleId=id;savedRevision=saved.revision;initialFingerprint=stable(saved.scenario);if(readCurrent){const url=new URL(location.href);url.searchParams.delete('source');url.searchParams.delete('session');history.replaceState(null,'',url);}render();status(draftDirty()?'配置已修改，点击“保存配置”即可。':'已读取保存的配置。');
 }catch(e){status(e.message,true);}finally{pending=false;updateControls();}}
$('reload').onclick=()=>guardDiscard(()=>initialize(true));updateControls();selectTab(tabForHash(),false);void initialize();
