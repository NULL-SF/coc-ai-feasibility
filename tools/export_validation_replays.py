"""Publish all eight held-out validation battles, including unsuccessful attacks."""
import json
from pathlib import Path
import torch
from coc_battle import HeadlessBattle, compile_army_plan
from tools.host_bionic_service import HostBionicService
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from training.layout_rollout import episode
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
CHECKPOINT=ROOT/'tactical-control-categorical/imitation-096.pt'
class Greedy:
 def __init__(self,head):self.head=head
 def act(self,o,h=None):
  with torch.no_grad():return self.head.act_batch([o],[h],greedy=True)[0]
def main():
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 state=torch.load(CHECKPOINT,map_location='cpu',weights_only=False);cfg=state['config'];fixed=cfg['fixed_attack']
 model=SharedSpatialPolicy(recurrent=True,tactical_context=cfg.get('tactical_context',False),tactical_categories=cfg.get('tactical_categories',False),wait_gate=cfg.get('wait_gate',False)).to('cuda:2').eval();model.load_state_dict(state['model'])
 records=[r for r in json.loads((ROOT/'th11-complete-catalog.json').read_text())['eligible'] if r['split'] in ('train','validation')]
 output=Path('visualization/ai-replays');entries=[]
 historical={r['layout_id']:r for r in json.loads((ROOT/'tactical-control-categorical/evaluation-096.json').read_text())['rows'] if r['split']=='validation' and r['greedy']}
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env:
  for i,item in enumerate(records):
   if item['split']!='validation':continue
   scenario,_=task_from_record(item,810000+i);scenario['policy_wait_ticks']=cfg['wait_ticks']
   e,_=episode(env,scenario,fixed['profile'],fixed['plan'],Greedy(model.combat),version=96,layout_id=item['entry']['id'],label='validation-replay-greedy')
   assert e['rejected_commands']==0
   actions=[]
   for interval in e['journal']:
    for c in interval['commands']:
     assert c['result']==0
     a={k:c[k] for k in ('kind','data','x','y','source','slot') if k in c};a.update(step=c['clock']);a.setdefault('x',0);a.setdefault('y',0);actions.append(a)
   rid=f'validation-th11-{item["entry"]["id"]}';sc=compile_army_plan(scenario,fixed['profile'],fixed['plan']);sc.update(id='ai-replay-'+rid,title='验证集雷龙攻击',actions=actions)
   env.reset(sc);commands=[]
   while not env.frame['ended']:
    start=env.frame['step'];n=min(240,16000-start)
    assert n>0
    batch=env.advance(n,[dict({k:v for k,v in a.items() if k!='step'},offset=a['step']-start) for a in actions if start<=a['step']<start+n],endpoint_only=True);commands.extend(batch['commands'])
   outcome=env.battle_outcome();assert all(c['result']==0 for c in commands)
   verified=all(outcome[k]==e['outcome'][k] for k in ('stars','destruction','remaining_native'))
   if not verified:raise RuntimeError(f'Replay outcome differs: {rid}: {e["outcome"]} vs {outcome}')
   bs=sc['layout']['buildings'];number=len(entries)+1
   row=dict(id=rid,title=f'验证 {number}/8 · {item["entry"]["name"]}',townhall=11,layout_id=item['entry']['id'],split='validation',suite='th11-tactical-validation-096',layout_details=dict(kind=item['entry']['kind'],buildings=len(bs),nonwall_buildings=sum(b['data']!=1000010 for b in bs)),source_run=str(CHECKPOINT.parent),checkpoint=str(CHECKPOINT),checkpoint_version=96,evaluation_version=96,recorded_outcome=e['outcome'],recorded_ticks=e['ticks'],command_count=len(actions),decisions=e['decisions'],scenario=sc,plan=fixed['plan'],profile=fixed['profile'],historical_evaluation=historical[item['entry']['id']],verification=dict(backend='host-bionic',outcome=outcome,ticks=env.frame['step'],exact_outcome_match=verified,command_count=len(commands),rejected_commands=0),scope='All eight validation layouts, fixed full EDrag army, frozen epoch96 categorical policy, greedy autonomous decisions. No selected successes, no teacher intervention.')
   (output/(rid+'.json')).write_text(json.dumps(row,ensure_ascii=False,indent=2));entries.append({k:v for k,v in row.items() if k not in ('scenario','profile','plan')});print(rid,e['outcome'],flush=True)
 index=json.loads((output/'index.json').read_text());index['replays']=entries+[r for r in index['replays'] if r.get('suite')!='th11-tactical-validation-096'];index['note']='包含完整8张验证阵型，成功与失败均保留；每局均列出原记录与CPU复演结果。'
 temp=output/'index.json.tmp';temp.write_text(json.dumps(index,ensure_ascii=False,indent=2));temp.replace(output/'index.json')
 (ROOT/'validation-replays-096.json').write_text(json.dumps(entries,ensure_ascii=False,indent=2))
 print('Exported',len(entries),'validation replays;',sum(e['recorded_outcome']['stars']==3 for e in entries),'three stars',flush=True)
if __name__=='__main__':main()
