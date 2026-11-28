"""Data-bound negative cases and deterministic inventory-preserving sampling."""
from copy import deepcopy
import json
from defense_configuration import inspect,edit
from engine_runtime import OUT,ROOT

def run():
 s=json.loads((OUT/'th11-original-controls.json').read_text());assert inspect(s)['known_bounds_passed']
 cases=[]
 def rejected(name,operation):
  try:edit(s,operation)
  except ValueError as e:cases.append({'case':name,'rejected':str(e)})
  else:raise AssertionError(name+' accepted')
 cannon=next(o for o in s['layout']['buildings'] if o['data']==1000008)
 rejected('TH11 max-level cannon',{'op':'level','group':'buildings','object_id':cannon['id'],'level':21})
 rejected('TH11 level110 King',{'op':'hero_level','data':28000000,'level':110})
 rejected('castle overflow',{'op':'reinforcements','units':[{'id':4000008,'lvl':0,'cnt':100}]})
 rejected('castle native received-level cap',{'op':'reinforcements','units':[{'id':4000000,'lvl':9,'cnt':1}]})
 top_cc=edit(s,{'op':'reinforcements','units':[{'id':4000000,'lvl':8,'cnt':1}]})
 assert top_cc['constraints']['known_bounds_passed']
 low=deepcopy(s);next(b for b in low['layout']['buildings'] if b['data']==1000001)['lvl']=4;low['defender']['town_hall_lvl']=4
 assert any('Eagle Artillery' in i['message'] for i in inspect(low)['issues'])
 cases.append({'case':'TH5 Eagle','rejected':True})
 cannons=[deepcopy(cannon) for _ in range(10)]
 for i,obj in enumerate(cannons):obj['id']=500900000+i;obj['lvl']=0
 low['layout']['buildings']=[o for o in low['layout']['buildings'] if o['data']!=1000008]+cannons
 assert any('Cannon 数量 10' in i['message'] for i in inspect(low)['issues'])
 cases.append({'case':'TH5 ten cannons','rejected':True})
 maximum=edit(s,{'op':'maximize_levels'})
 assert all(o['level']==o['max_level'] for o in maximum['constraints']['objects'])
 assert all(h['level']==h['max_level'] for h in maximum['constraints']['heroes'])
 for group in ('army','spells','heroes'):
  assert [(o['data'],o['count']) for o in maximum['scenario'][group]]==[(o['data'],o['count']) for o in s[group]]
 assert maximum['scenario']['level_profile']['equipment_maximized'] is False
 lowking=edit(s,{'op':'hero_level','data':28000000,'level':30})['scenario']
 assert next(h for h in lowking['defender']['hero_upgrade'] if h['id']==28000000)['cnt']==29
 hall=next(o for o in lowking['layout']['buildings'] if o['data']==1000071)
 assert hall['heroLevel0']['hero_level']==29
 cc=edit(s,{'op':'reinforcements','units':[{'id':4000000,'lvl':0,'cnt':10}]})['scenario']
 assert cc['defender']['castle_used']==10
 a=edit(s,{'op':'randomize','seed':123})['scenario'];b=edit(s,{'op':'randomize','seed':123})['scenario'];assert a==b
 for group in ('buildings','traps','heroFlags'):
  assert sorted((o['id'],o['data'],o['lvl']) for o in s['layout'][group])==sorted((o['id'],o['data'],o['lvl']) for o in a['layout'][group])
 assert a['layout']!=s['layout'] and not a['actions']
 for seed in range(50):assert edit(s,{'op':'randomize','seed':seed})['constraints']['known_bounds_passed']
 from extended_scenario import validate_scenario
 tampered=deepcopy(a);next(o for o in tampered['layout']['buildings'] if o['data']==1000008)['lvl']=20
 try:validate_scenario(tampered)
 except ValueError:cases.append({'case':'exported bounded draft tampered on reload','rejected':True})
 else:raise AssertionError('Bounded policy bypassed on import')
 for name,rows in [('hero_upgrade',[{'id':28000000,'cnt':-1}]),
                   ('hero_upgrade',[{'id':28000000,'cnt':9999}]),
                   ('hero_upgrade',[{'id':4000000,'cnt':0}]),
                   ('hero_states',[{'id':28000000,'cnt':'3'}])]:
  malformed=deepcopy(s);malformed['defender'][name]=rows
  try:validate_scenario(malformed)
  except ValueError:cases.append({'case':'malformed native avatar '+name+' '+str(rows),'rejected':True})
  else:raise AssertionError('Malformed native avatar accepted')
 out={'passed':True,'native_editor_test_included':False,'full_legality_verified':False,'negative_cases':cases,'deterministic_seeds_checked':50}
 (ROOT/'android-runtime/defense-configuration-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':run()
