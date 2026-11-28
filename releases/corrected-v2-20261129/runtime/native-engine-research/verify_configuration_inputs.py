"""Regression: reject malformed/ignored composition fields and avatar corruption."""
import json
from copy import deepcopy
from engine_runtime import OUT,ROOT
from defense_configuration import edit
from extended_scenario import validate_scenario

def run():
 source=json.loads((OUT/'th11-original-controls.json').read_text());s=edit(source,{'op':'full_configuration','townhall':11})['scenario'];rows=[]
 cases=[('unknown_selection',{'armyy':[]}),('unknown_guardian_below_th18',{'guardian':107000000}),('selection_array',[]),('selection_string','army'),('equipment_array',{'equipment':[]}),('equipment_unknown_hero',{'equipment':{'999':[90000000,90000001]}}),('defending_heroes_object',{'defending_heroes':{}}),('army_row_scalar',{'army':[1]}),('army_row_missing_id',{'army':[{'count':1}]}),('donation_row_scalar',{'defender_reinforcements':[1]})]
 for name,selection in cases:
  try:edit(s,{'op':'full_configuration','selection':selection})
  except ValueError:rows.append({'case':name,'passed':True})
  except Exception as e:rows.append({'case':name,'passed':False,'error':type(e).__name__+': '+str(e)})
  else:rows.append({'case':name,'passed':False,'error':'silently accepted'})
 for side in ['attacker','defender']:
  for name,mutate in [('hero_disabled',lambda a:a[side]['hero_states'][0].update(cnt=0)),('hero_states_missing',lambda a:a[side].pop('hero_states')),('unit_override',lambda a:a[side].update(unit_upgrades=[{'id':4000000,'cnt':0}])),('spell_override',lambda a:a[side].update(spell_upgrades=[{'id':26000000,'cnt':0}]))]:
   a=deepcopy(s);mutate(a)
   try:validate_scenario(a)
   except ValueError:rows.append({'case':side+'_'+name,'passed':True})
   else:rows.append({'case':side+'_'+name,'passed':False,'error':'silently accepted'})
 for name,data,field,value in [('gearup_not_unlocked',1000008,'attack_mode',True),('non_boolean_mode',1000021,'attack_mode','false'),('unsupported_trap_mode',12000000,'air_mode',True)]:
  a=deepcopy(s);next(o for o in a['layout']['traps' if field=='air_mode' else 'buildings'] if o['data']==data)[field]=value
  try:validate_scenario(a)
  except ValueError:rows.append({'case':name,'passed':True})
  else:rows.append({'case':name,'passed':False,'error':'silently accepted'})
 for th in [17,18]:
  r=edit(s,{'op':'full_configuration','townhall':th});obj=next(o for o in r['constraints']['objects'] if o['data']==1000079);assert obj['mode_field']=='attack_mode'
  for mode in [False,True]:
   a=edit(r['scenario'],{'op':'mode','group':'buildings','object_id':obj['id'],'field':'attack_mode','value':mode})['scenario'];assert next(o for o in a['layout']['buildings'] if o['id']==obj['id'])['attack_mode']==mode
   rows.append({'case':f'th{th}_multi_gear_{mode}','passed':True})
 for field in ['character_item_upgrades','character_item_equipped_characters','character_item_equipped_slots']:
  a=deepcopy(s);a['attacker'][field].append(90000000)
  try:validate_scenario(a)
  except ValueError:rows.append({'case':'odd_'+field,'passed':True})
  except Exception as e:rows.append({'case':'odd_'+field,'passed':False,'error':str(e)})
  else:rows.append({'case':'odd_'+field,'passed':False,'error':'silently accepted'})
 out={'passed':all(r['passed'] for r in rows),'cases':rows};(ROOT/'android-runtime/configuration-audit/input-validation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
 if not out['passed']:raise SystemExit(1)
if __name__=='__main__':run()
