"""Both Recall containers in the actual original HUD at once."""
import json,urllib.request
from pathlib import Path
from coc_battle import compile_army_plan
from training.layout_tasks import permanent_attack_profile
B='http://127.0.0.1:8766/api/';OUT=Path('runs/full-discussion-audit-20261123')
def api(p,d=None):
 r=urllib.request.Request(B+p,data=None if d is None else json.dumps(d).encode(),headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(r,timeout=150))
def advance(actions=(),steps=1):
 s=api('advance',dict(steps=steps,actions=list(actions),view_only=True));assert all(c['result']==0 for c in s['commands']);return s
def snap(n):
 c=api('original-controls');(OUT/(n+'.json')).write_text(json.dumps(c,indent=2));(OUT/(n+'.jpg')).write_bytes(urllib.request.urlopen(B+'frame.jpg').read())
 return sum(x['count']>0 and x['data']==26000053 for x in c['cards'])
def main():
 s=json.load(open('native-engine-research/international-18.647.5/th11-original-controls.json'))
 p=permanent_attack_profile(18);s=compile_army_plan(s,p,dict(army=[dict(type_id=4000000,count=8)],spells=[dict(type_id=26000053,count=1)],reinforcements=[dict(type_id=26000053,count=1)]));s['actions']=[]
 api('create',dict(scenario=s,view_only=True));advance([],8)
 advance([dict(kind='troop',data=4000000,x=1,y=y,offset=0) for y in (15,35) for _ in range(4)])
 advance([dict(kind='spell',data=26000053,source='army',x=1,y=15,offset=0),dict(kind='spell',data=26000053,source='donated',x=1,y=35,offset=1)],100)
 counts=[snap('recall-two-groups')];assert counts[-1]==2,counts
 for source in ('army','donated'):
  advance([dict(kind='recall',data=0,source=source,group_index=0,x=1,y=24)])
  counts.append(snap('recall-after-'+source))
 assert counts==[2,1,0],counts
 r=dict(passed=True,remaining_hand_cards=counts,scope='Own and donated Recall groups coexist; selecting one does not consume the other; native HUD empty after both redeployments.')
 (OUT/'recall-display-multigroup.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
if __name__=='__main__':main()
