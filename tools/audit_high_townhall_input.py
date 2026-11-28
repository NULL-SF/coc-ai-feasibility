"""Read back actual TH18 layout/guardian configuration through original serializers."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import permanent_attack_profile
from original_layout_scene import serialize_original_level,serialize_original_avatar

def main():
 out=ROOT/'runs/unified-v2-full-review-20261122';out.mkdir(exist_ok=True)
 catalog=json.loads((ROOT/'runs/full-attack-coverage-20261122/catalog-permanent.json').read_text());records=[r for r in catalog['eligible'] if r['entry']['townhall']==18];rows=[]
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env:
  for item in records:
   s=item['scenario'];env.reset(s,attack_options=permanent_attack_profile(18),army_plan=dict(army=[dict(type_id=4000000,count=1)]))
   v=serialize_original_level(env.runtime,env.env.level);native_th=next(b for b in v['buildings'] if b['data']==1000001);source_th=next(b for b in s['layout']['buildings'] if b['data']==1000001)
   def summarize(h):return {k:x for k,x in h.items() if k in ('data','lvl','wp_lvl','minilvl') or 'guardian' in k.lower()}
   def levels(layout):return sorted((b['data'],b['x'],b['y'],b.get('lvl',0)) for b in layout['buildings'])
   row=dict(id=item['entry']['id'],split=item['split'],source_th=summarize(source_th),native_th=summarize(native_th),source_manager=s['layout'].get('guardian_manager'),native_manager=v.get('guardian_manager'),same_building_levels_positions=levels(s['layout'])==levels(v))
   rows.append(row);print(json.dumps(row),flush=True)
 (out/'th18-native-input.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
