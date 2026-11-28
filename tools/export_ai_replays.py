import gzip,json,pathlib
from coc_battle import compile_army_plan
root=pathlib.Path.cwd(); run=root/'runs/layout-exploration-20261116/cpu-resume-long-gru-20261119';catalog=json.loads((root/'runs/layout-exploration-20261116/catalog.json').read_text());items={x['entry']['id']:x for x in catalog['eligible']};latest={}
with gzip.open(run/'episodes.jsonl.gz','rt') as f:
 for line in f:
  r=json.loads(line)
  if r['label']=='test':latest[r['layout_id']]=r
rows=[]
for th in [9,11,13,15,17]:
 candidates=[r for r in latest.values() if r['stars']==3 and r['profile']['townhall_level']==th]
 if not candidates:continue
 r=min(candidates,key=lambda r:r['ticks']);item=items[r['layout_id']];scenario=compile_army_plan(item['scenario'],r['profile'],r['plan']);actions=[]
 for j in r['journal']:
  for c in j['commands']:
   a={k:c[k] for k in ['kind','data','x','y','source','slot'] if k in c};a.update(step=c['clock']);a.setdefault('x',0);a.setdefault('y',0);actions.append(a)
 assert len(actions)<=100
 rid=f'th{th}-{r["layout_id"]}';scenario.update(id='ai-replay-'+rid,title=f'AI 三星对局 · {th} 本',actions=actions)
 row=dict(id=rid,title=f'{th} 本 · {item["entry"]["name"]}',townhall=th,layout_id=r['layout_id'],source_run=str(run.relative_to(root)),checkpoint_version=240,evaluation_version=r['version'],split='test',recorded_outcome=r['outcome'],recorded_ticks=r['ticks'],command_count=len(actions),scenario=scenario,plan=r['plan'],profile=r['profile'],verification=None)
 (root/'visualization/ai-replays'/f'{rid}.json').write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n');rows.append({k:v for k,v in row.items() if k not in ['scenario','profile','plan']})
(root/'visualization/ai-replays/index.json').write_text(json.dumps(dict(replays=rows,note='由真实评估动作日志重新推演；历史记录为三星。未保存原始 RNG 快照，重新推演结果单独核对，不保证逐 tick 完全相同。'),ensure_ascii=False,indent=2)+'\n');print([(r['id'],r['recorded_ticks'],r['command_count']) for r in rows])
