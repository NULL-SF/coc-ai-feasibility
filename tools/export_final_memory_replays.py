"""Publish final-stage high-destruction two/three-star memory replays."""
import gzip,json,zlib,mmap
from pathlib import Path
from coc_battle import HeadlessBattle,compile_army_plan
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record
BASE=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
OUT=Path('visualization/ai-replays')
SUITE='typed-memory-final-high-destruction'
def main():
 catalog=json.loads((BASE/'th11-ordinary-home-21train-6validation-v1.json').read_text())
 records={r['entry']['id']:r for r in catalog['eligible']}
 selected=[]
 for arm in ('gru','transformer'):
  directory=BASE/f'typed-memory-{arm}-fresh-20261121-direct';cfg=json.loads((directory/'config.json').read_text());latest={};count=0
  # Each trainer restart appends a fresh gzip member. Read the latest
  # valid member independently; an interrupted older member may be corrupt.
  path=directory/'episodes.jsonl.gz'
  with path.open('rb') as raw,mmap.mmap(raw.fileno(),0,access=mmap.ACCESS_READ) as data:
   offset=len(data)
   while True:
    offset=data.rfind(b'\x1f\x8b\x08',0,offset)
    if offset<0:raise RuntimeError('No readable current journal member')
    try:
     d=zlib.decompressobj(31);prefix=d.decompress(data[offset:offset+65536])
     if prefix.startswith(b'{'):break
    except zlib.error:pass
   d=zlib.decompressobj(31);pending=b''
   for pos in range(offset,len(data),65536):
    pending+=d.decompress(data[pos:pos+65536])
    lines=pending.split(b'\n');pending=lines.pop()
    for line in lines:
     try:e=json.loads(line)
     except json.JSONDecodeError:continue
     count+=1
     if e['version']>=240 and e['stars'] in (2,3) and e['outcome']['destruction']>=90 and e['rejected_commands']==0 and e['layout_id'] in records:
      key=(records[e['layout_id']]['split'],e['stars'],e['layout_id'])
      previous=latest.get(key)
      rank=lambda row:(row[1]['outcome']['destruction'],row[1]['version'],row[0])
      if previous is None or rank((count,e))>rank(previous):latest[key]=(count,e)
  used=set()
  for split in ('validation','train'):
   for stars in (3,2):
    candidates=sorted([v for (s,k,_),v in latest.items() if s==split and k==stars],key=lambda v:(v[1]['outcome']['destruction'],v[1]['version'],v[0]),reverse=True)
    distinct=[v for v in candidates if v[1]['layout_id'] not in used]
    if not candidates:raise RuntimeError(f'No final-stage candidate: {arm}/{split}/{stars}')
    order,e=(distinct or candidates)[0];used.add(e['layout_id'])
    selected.append((arm,directory,cfg,order,e))
 entries=[]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,reuse_runtime=True) as env:
  for arm,directory,cfg,order,e in selected:
   item=records[e['layout_id']];scenario,_=task_from_record(item,0)
   if 'attacker_hero_modes' in cfg:scenario.setdefault('attacker',{})['hero_modes']=cfg['attacker_hero_modes']
   actions=[]
   for interval in e['journal']:
    for c in interval['commands']:
     assert c['result']==0
     a={k:c[k] for k in ('kind','data','x','y','source','slot') if k in c};a.update(step=c['clock']);a.setdefault('x',0);a.setdefault('y',0);actions.append(a)
   rid=f'typed-{arm}-v{e["version"]}-{item["split"]}-{e["layout_id"]}-{order}'
   scenario=compile_army_plan(scenario,e['profile'],e['plan']);scenario.update(id='ai-replay-'+rid,title=f'{arm.upper()} 收官高摧毁率回放',actions=actions)
   env.reset(scenario);commands=[]
   while not env.frame['ended']:
    start=env.frame['step'];n=min(240,16000-start);assert n>0
    acts=[dict({k:v for k,v in a.items() if k!='step'},offset=a['step']-start) for a in actions if start<=a['step']<start+n]
    commands.extend(env.advance(n,acts,endpoint_only=True)['commands'])
   outcome=env.battle_outcome();assert all(c['result']==0 for c in commands)
   assert all(outcome[k]==e['outcome'][k] for k in ('stars','destruction','remaining_native')),(rid,outcome,e['outcome'])
   bs=scenario['layout']['buildings'];split_name='训练集' if item['split']=='train' else '检测集'
   row=dict(id=rid,title=f'{arm.upper()} · 第{e["version"]}轮 · {split_name} · {item["entry"]["name"]}',townhall=11,layout_id=e['layout_id'],split=item['split'],suite=SUITE,source_run=str(directory),checkpoint_version=e['version'],evaluation_version=e['version'],recorded_outcome=e['outcome'],recorded_ticks=e['ticks'],command_count=len(actions),decisions=e['decisions'],layout_details=dict(kind=item['entry']['kind'],buildings=len(bs),nonwall_buildings=sum(x['data']!=1000010 for x in bs)),scenario=scenario,plan=e['plan'],profile=e['profile'],verification=dict(backend='host-bionic',outcome=outcome,ticks=env.frame['step'],exact_outcome_match=True,command_count=len(commands),rejected_commands=0),scope='Actual recent training/validation journal; ordinary home layouts; original command ticks and fixed army retained.')
   (OUT/(rid+'.json')).write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n');entries.append({k:v for k,v in row.items() if k not in ('scenario','profile','plan')});print(rid,outcome,flush=True)
 archive=OUT/'index-before-final-memory.json'
 if not archive.exists():archive.write_bytes((OUT/'index.json').read_bytes())
 index=json.loads((OUT/'index.json').read_text());index['replays']=entries;index['note']='GRU/Transformer 第240轮及之后的二星高摧毁率与三星精选；来自真实动作日志，全部经原版CPU复演核对。精选展示不代表整体成功率。'
 tmp=OUT/'index.json.tmp';tmp.write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n');tmp.replace(OUT/'index.json')
 (BASE/'typed-memory-comparison-20261121-direct/final-replays.json').write_text(json.dumps(entries,ensure_ascii=False,indent=2)+'\n')
 print('Published',len(entries),flush=True)
if __name__=='__main__':main()
