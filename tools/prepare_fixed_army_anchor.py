"""Prepare a legal fixed TH11 army and TRAIN-only anchor feasibility pilot."""
import json,gzip,pickle
from pathlib import Path
from training.layout_tasks import attack_profile
from coc_battle import validate_army_plan
ROOT=Path('runs/attack-model-research-20261119-max');OUT=ROOT/'fixed-army-anchors'
def main():
 OUT.mkdir(exist_ok=True)
 profile=attack_profile(11)
 plan=dict(schema_version='coc-army-plan-v1',army=[dict(type_id=4000059,count=8),dict(type_id=4000005,count=4)],spells=[dict(type_id=26000002,count=3),dict(type_id=26000005,count=5)],heroes=[dict(type_id=i,count=1) for i in [28000000,28000001,28000002]],reinforcements=[],equipment=[dict(hero_type_id=28000000,item_type_ids=[90000000,90000001]),dict(hero_type_id=28000001,item_type_ids=[90000002,90000003]),dict(hero_type_id=28000002,item_type_ids=[90000004,90000005])])
 validate_army_plan(plan,profile)
 index=json.loads((ROOT/'corpus427/results.json').read_text());selected=[r for r in index if r['th']==11 and r['stars']==3][:3];cases=[]
 for row in selected:
  with gzip.open(ROOT/'corpus427'/f"teacher-{row['index']:03d}.pkl.gz",'rb') as f:r=pickle.load(f)
  cases.append(dict(case=r['case'],reference_episode=r['episode']))
 with gzip.open(OUT/'th11-cases.pkl.gz','wb') as f:pickle.dump(cases,f)
 (OUT/'th11-fixed-plan.json').write_text(json.dumps(dict(profile=profile,plan=plan),indent=2))
 protocol=dict(version='fixed-army-anchor-v1',apk='18.647.5; bundled18.647.3',first_anchor='TH11 fixed8ElectroDragons+4Balloons,3Rage+5Freeze,King/Queen/Warden and fixed ordinary equipment; legal260army/11spell capacities; no donated siege or reinforcements.',layouts=[r['case']['entry']['id'] for r in cases],split='TRAIN only; source defense unchanged',reachability='Existing reference armies have verified native3-star programs. The new classic candidate army is legal but not yet proven3-star on these maps; do not transfer reachability between armies.',stages=['Native legality and reachability pilot; keep exact native successful program if found. A failed weak-policy/template pilot does not prove impossible.','Fixed one army and one layout: learn battle actions including timing; compare original versus multi-duration WAIT once reachability is established.','Same fixed army, multiple TRAIN layouts and untouched same-TH heldout layouts; measure transfer.','Add other TH/army anchors, then restore army selection and alternating training.'],success='Initial anchor target: greedy three-star plus at least18/20 sampled three-star attacks; repeated identical deterministic replays are not20 independent policy trials.',future_candidates=[dict(th=9,army='LavaLoon or ground Hog variant; local-version legality and native feasibility pending'),dict(th=13,army='Queen-charge Miner/Hog candidate; full supported resource requirements to audit'),dict(th=16,army='Root Rider ground candidate; local-version legality and native feasibility pending')],scope='Classic army families are candidate anchors, not claims of current-meta optimality. Existing historical small-map fitting is not this fixed classic-army experiment.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2));print(json.dumps(dict(validated=True,cases=len(cases),output=str(OUT)),ensure_ascii=False))
if __name__=='__main__':main()
