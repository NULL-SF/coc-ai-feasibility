"""Original resident HUD recall groups and redeployment, including donated Recall."""
import json,urllib.request
from pathlib import Path
from coc_battle import compile_army_plan
from training.layout_tasks import permanent_attack_profile
B='http://127.0.0.1:8766/api/';OUT=Path('runs/reinforcement-recall-audit-20261123')
def api(p,d=None):
 r=urllib.request.Request(B+p,data=None if d is None else json.dumps(d).encode(),headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(r,timeout=150))
def advance(actions=(),steps=1):return api('advance',dict(steps=steps,actions=list(actions),view_only=True))
def snap(n):
 d=dict(state=api('state'),controls=api('original-controls'));(OUT/(n+'.json')).write_text(json.dumps(d,indent=2));(OUT/(n+'.jpg')).write_bytes(urllib.request.urlopen(B+'frame.jpg').read());return d

def main():
 source=json.load(open('native-engine-research/international-18.647.5/th11-original-controls.json'));p=permanent_attack_profile(18);rows=[]
 for donated in (False,True):
  plan=dict(army=[dict(type_id=4000000,count=3)])
  plan['reinforcements' if donated else 'spells']=[dict(type_id=26000053,count=1)]
  s=compile_army_plan(source,p,plan);s['actions']=[];api('create',dict(scenario=s,view_only=True));advance([],8)
  advance([dict(kind='troop',data=4000000,x=1,y=24) for _ in range(3)])
  advance([dict(kind='spell',data=26000053,source='donated' if donated else 'army',x=1,y=24)],100)
  before=snap('recall-'+('donated' if donated else 'army')+'-hand')
  r=advance([dict(kind='recall',data=0,source='donated' if donated else 'army',group_index=0,x=1,y=18)])
  assert r['commands'][-1]['command_type']==7654 and r['commands'][-1]['result']==0,r['commands'][-1]
  after=snap('recall-'+('donated' if donated else 'army')+'-redeployed')
  rows.append(dict(source='donated' if donated else 'army',passed=True,cards_before=before['controls']['cards'],cards_after=after['controls']['cards'],command=r['commands'][-1]));print('display recall',donated,'passed',flush=True)
 (OUT/'display-report.json').write_text(json.dumps(dict(passed=True,cases=rows),indent=2)+'\n')
if __name__=='__main__':main()
