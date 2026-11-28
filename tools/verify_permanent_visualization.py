"""Exercise the deployed Android/GLES display for every permanent TH18 option."""
import json,time,urllib.request,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import compile_army_plan
from training.curriculum import make_task
from training.layout_tasks import permanent_attack_profile
from full_configuration import equipment_options
from original_data_catalog import record,level_value
OUT=ROOT/'runs/permanent-visualization-20261122'
def api(path,data=None):
 req=urllib.request.Request('http://127.0.0.1:8766/api/'+path,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
 try:return json.load(urllib.request.urlopen(req,timeout=180))
 except urllib.error.HTTPError as e:raise RuntimeError(e.read().decode()) from e

def cases(p):
 for o in p['army']:
  ident=o['type_id'];siege=o['siege'];plan=dict(army=[dict(type_id=ident,count=1)])
  if siege:plan['reinforcements']=[dict(type_id=4000000,count=3)]
  yield 'army:'+str(ident),plan,[dict(step=8,kind='siege' if siege else 'troop',data=ident,x=1,y=24,source='army')]+([dict(step=32,kind='unload',data=ident,x=0,y=0)] if siege else [])
 for o in p['spells']:
  yield 'spell:'+str(o['type_id']),dict(army=[dict(type_id=4000000,count=1)],spells=[dict(type_id=o['type_id'],count=1)]),[dict(step=8,kind='troop',data=4000000,x=1,y=24),dict(step=16,kind='spell',data=o['type_id'],x=1,y=24)]
 for h in p['heroes']:
  ident=h['type_id']
  for mode in ([0,1] if level_value(record('heroes',ident),0,'HasAltMode','FALSE')=='TRUE' else [None]):
   yield f'hero:{ident}:{0 if mode is None else mode}',dict(heroes=[dict(type_id=ident,count=1)],hero_modes=[] if mode is None else [dict(hero_type_id=ident,mode=mode)]),[dict(step=8,kind='hero',data=ident,x=1,y=24),dict(step=180,kind='ability',data=ident,x=0,y=0)]
 for pet in p['pets']:
  yield 'pet:'+str(pet['type_id']),dict(heroes=[dict(type_id=28000001,count=1)],pets=[dict(hero_type_id=28000001,pet_type_id=pet['type_id'])]),[dict(step=8,kind='hero',data=28000001,x=1,y=24)]
 for o in p['equipment']:
  ident=o['type_id'];h=next(h for h in p['heroes'] if any(e['data']==ident for e in equipment_options(18,dict(data=h['type_id'],level=h['level'],name=record('heroes',h['type_id'])['name']))));opts=equipment_options(18,dict(data=h['type_id'],level=h['level'],name=record('heroes',h['type_id'])['name']));partner=next(e['data'] for e in opts if e['data']!=ident)
  yield 'equipment:'+str(ident),dict(heroes=[dict(type_id=h['type_id'],count=1)],equipment=[dict(hero_type_id=h['type_id'],item_type_ids=[ident,partner])]),[dict(step=8,kind='hero',data=h['type_id'],x=1,y=24),dict(step=180,kind='ability',data=h['type_id'],x=0,y=0)]
 for o in p['reinforcements']:
  ident=o['type_id'];spell=ident//1000000==26;siege=o['siege']
  if o['housing']>p['capacities']['reinforcement_spell_housing' if spell else 'reinforcement_housing'] and not siege:continue
  rows=[dict(step=8,kind='spell' if spell else 'siege' if siege else 'reinforcement',data=ident if spell or siege else 16000000,x=1,y=24,source='donated')]
  if siege:rows.append(dict(step=32,kind='unload',data=ident,x=0,y=0))
  yield 'donated:'+str(ident),dict(army=[dict(type_id=4000000,count=1)],reinforcements=[dict(type_id=ident,count=1)]),rows
 yield 'recall:preset',dict(army=[dict(type_id=4000000,count=4)],spells=[dict(type_id=26000053,count=1)]),[dict(step=8+i,kind='troop',data=4000000,x=1,y=24) for i in range(4)]+[dict(step=24,kind='spell',data=26000053,x=1,y=24),dict(step=110,kind='recall',data=0,source='army',group_index=0,x=1,y=20)]

def main():
 OUT.mkdir(exist_ok=True,parents=True);p=permanent_attack_profile(18);base,_=make_task();rows=[];allcases=list(cases(p));start=time.time()
 if '--retry' in sys.argv:
  previous=json.loads((OUT/'report.json').read_text());passed={r['name']:r for r in previous['results'] if r['passed'] and r['name']!='recall:preset'};rows=list(passed.values());allcases=[c for c in allcases if c[0] not in passed]
 for index,(name,plan,actions) in enumerate(allcases):
  try:
   s=compile_army_plan(base,p,plan);s.update(id='visual-audit-'+name,actions=actions)
   state=api('create',dict(scenario=s,view_only=True));assert not state.get('error'),state.get('error')
   if name=='recall:preset':
    actions=api('export')['scenario']['actions'];assert actions[-1]['group_index']==0
   end=max(240,max(a['step'] for a in actions)+60)
   while state['frame']['step']<end and not state['frame']['ended']:
    clock=state['frame']['step'];n=min(240,end-clock);batch=[dict({k:v for k,v in a.items() if k!='step'},offset=a['step']-clock) for a in actions if clock<=a['step']<clock+n];state=api('advance',dict(steps=n,actions=batch,view_only=True,expected_battle_id=state['battle_id']));assert not state.get('error'),state.get('error')
   commands=state['commands'];assert len(commands)==len(actions),(len(commands),len(actions));assert all(c['result']==0 for c in commands),commands
   with urllib.request.urlopen('http://127.0.0.1:8766/api/frame.jpg',timeout=30) as image:jpeg=image.read()
   assert jpeg[:2]==b'\xff\xd8' and len(jpeg)>1000
   if name.startswith('pet:'): (OUT/(name.replace(':','-')+'.jpg')).write_bytes(jpeg)
   row=dict(name=name,passed=True,commands=len(commands),step=state['frame']['step'],frame_bytes=len(jpeg))
  except Exception as e:row=dict(name=name,passed=False,error=str(e))
  rows.append(row);(OUT/'progress.json').write_text(json.dumps(dict(total=len(allcases),completed=len(rows),elapsed=time.time()-start,results=rows),indent=2));print(index+1,'/',len(allcases),json.dumps(row),flush=True)
 report=dict(passed=all(r['passed'] for r in rows),cases=len(rows),results=rows,compute=api('compute'),scope='Deployed 8766 Android/GLES create, original scheduled command execution, nonempty rendered JPEG for all permanent max-TH choices; effect lifecycle reports remain separate.')
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print('FINAL',report['passed'],flush=True)
if __name__=='__main__':main()
