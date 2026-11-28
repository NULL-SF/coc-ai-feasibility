"""Export actual neural-policy capability runs, clearly marked as TRAIN maps."""
import json,pickle,torch
from pathlib import Path
from coc_battle import HeadlessBattle,compile_army_plan
from tools.host_bionic_service import HostBionicService
from training.spatial_models import SharedSpatialPolicy
from training.layout_rollout import episode
from tools.probe_real_layout_learning import OUT
class Greedy:
 def __init__(self,head):self.head=head
 def act(self,obs,hidden=None):return self.head.act(obs,hidden,greedy=True)
def main():
 torch.set_num_threads(1);selected=pickle.load((OUT/'teachers.pkl').open('rb'));state=torch.load(OUT/'existing-head-fit.pt',map_location='cpu',weights_only=False);model=SharedSpatialPolicy().to('cuda:4');model.load_state_dict(state['model']);output=Path('visualization/ai-replays');index=json.loads((output/'index.json').read_text());entries=[]
 catalog=json.loads(Path('runs/layout-exploration-20261116/catalog.json').read_text());lookup={r['entry']['id']:r for r in catalog['eligible']}
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  for row in selected:
   c=row['case'];e,_=episode(env,c['scenario'],c['profile'],c['plan'],Greedy(model.combat),version=0,layout_id=c['train_id'],label='capacity-neural-policy-greedy')
   if e['stars']!=3:raise RuntimeError(f'Capability replay did not reproduce: {c["th"]} {e["outcome"]}')
   actions=[]
   for interval in e['journal']:
    for command in interval['commands']:
     if command.get('result')!=0:continue
     a={k:command[k] for k in ('kind','data','x','y','source','slot') if k in command};a.update(step=command['clock']);a.setdefault('x',0);a.setdefault('y',0);actions.append(a)
   scenario=compile_army_plan(c['scenario'],c['profile'],c['plan']);rid=f'capacity-th{c["th"]}-{c["train_id"]}';scenario.update(id='ai-replay-'+rid,title=f'{c["th"]}本 · 训练集能力验证',actions=actions)
   env.reset(scenario);command_results=[]
   while not env.frame['ended']:
    start=env.frame['step'];n=min(240,16000-start);batch=env.advance(n,[{**{k:v for k,v in a.items() if k!='step'},'offset':a['step']-start} for a in actions if start<=a['step']<start+n],endpoint_only=True);command_results.extend(batch['commands'])
   native=env.battle_outcome()
   if native['stars']!=3 or native['destruction']!=100:raise RuntimeError('Exported native command replay failed')
   item=lookup[c['train_id']];bs=c['scenario']['layout']['buildings'];details=dict(kind=item['entry']['kind'],buildings=len(bs),nonwall_buildings=sum(b['data']!=1000010 for b in bs))
   record=dict(id=rid,title=f'{c["th"]} 本 · 训练集能力验证 · {item["entry"]["name"]}',townhall=c['th'],layout_id=c['train_id'],layout_details=details,source_run=str(OUT),checkpoint=str(OUT/'existing-head-fit.pt'),checkpoint_version=0,evaluation_version=0,split='train-capability',recorded_outcome=e['outcome'],recorded_ticks=e['ticks'],command_count=len(actions),scenario=scenario,plan=c['plan'],profile=c['profile'],verification=dict(backend='host-bionic',outcome=native,ticks=env.frame['step'],three_star=True,command_results=[{k:v for k,v in x.items() if k in ('kind','data','clock','result')} for x in command_results]),scope='Fixed-army capability test on four original TRAIN layouts. Recorded by a neural policy using live public states, without reading teacher actions; not a generalization/test result.')
   (output/(rid+'.json')).write_text(json.dumps(record,ensure_ascii=False,indent=2));entries.append({k:v for k,v in record.items() if k not in ('scenario','profile','plan')});print(rid,native,flush=True)
 index['replays']=[r for r in index['replays'] if not r['id'].startswith('capacity-th')]+entries;temp=output/'index.json.tmp';temp.write_text(json.dumps(index,ensure_ascii=False,indent=2));temp.replace(output/'index.json')
 (OUT/'capacity-replays.json').write_text(json.dumps(entries,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
