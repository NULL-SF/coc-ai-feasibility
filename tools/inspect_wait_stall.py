"""Bounded inspection of an observed policy stall; no altered engine rules."""
import json,pickle,torch
from pathlib import Path
from coc_battle import HeadlessBattle
from coc_battle.spatial import SpatialObserver,native_actions
from tools.host_bionic_service import HostBionicService
from training.spatial_models import SharedSpatialPolicy
from tools.probe_real_layout_learning import OUT

def main():
 torch.set_num_threads(1);selected=pickle.load((OUT/'teachers.pkl').open('rb'));r=next(r for r in selected if r['case']['th']==12);case=r['case'];m=SharedSpatialPolicy().to('cuda:0');m.load_state_dict(torch.load(OUT/'continued-full.pt',map_location='cpu',weights_only=False)['model']);records=[]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env:
  env.reset(case['scenario'],attack_options=case['profile'],army_plan=case['plan']);observer=SpatialObserver(env.initial_scenario,case['profile']);hidden=None;index=0;waits=0
  while not env.frame['ended'] and index<400:
   obs=observer.build(env.frame,env.policy_state(),previous_ticks=8 if index else 0)
   with torch.no_grad():
    d,v,hidden,aux=m.combat.distributions(obs,hidden);ri=int(d.logits.argmax());cell,count=m.combat.conditional(obs,ri,aux);action=dict(resource=ri,count_index=int(count.logits.argmax()))
    if cell is not None:action['cell']=int(cell.logits.argmax())
   if index<16:
    t=r['steps'][index];tr=t['observation']['resources'][t['action']['resource']];ri=next(i for i,x in enumerate(obs['resources']) if x['kind']==tr['kind'] and x['type_id']==tr['type_id'] and x.get('source','army')==tr.get('source','army'));action=dict(t['action'],resource=ri)
   chosen=obs['resources'][action['resource']];waits=waits+1 if chosen['kind']=='wait' else 0
   if index%16==0 or waits==128:
    snapshot=dict(index=index,step=env.frame['step'],wait_streak=waits,chosen=chosen['kind'],resources=[dict(kind=x['kind'],type_id=x['type_id'],probability=float(d.probs[i]),remaining_count=x['features'][1]*400,housing_per_unit=x['features'][5]*50) for i,x in enumerate(obs['resources'])],inventory=[{k:x[k] for k in ('kind','type_id','remaining','selected') if k in x} for x in obs['items']],friendly_live_count=float(obs['grid'][7].sum()),outcome=env.battle_outcome())
    records.append(snapshot);print(json.dumps(snapshot),flush=True);(OUT/'wait-stall-inspection.json').write_text(json.dumps(dict(scope='TH12 TRAIN map, same fixed army and original engine; 16 teacher opening decisions then greedy 360-pass policy. Bounded nonterminal inspection, not scored as a completed battle.',snapshots=records),indent=2))
   if waits>=128:break
   batch=env.advance(8,native_actions(obs,action),endpoint_only=True);observer.record(batch['commands'],dict(kind=chosen['kind'],**action));index+=1
if __name__=='__main__':main()
