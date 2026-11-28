"""Native roundtrip for every offered equipment and all exposed defense modes."""
import json,urllib.request
from engine_runtime import ROOT
from full_configuration import choices
from defense_configuration import edit
BASE='http://127.0.0.1:8766/api/'
def api(path,data=None):
 req=urllib.request.Request(BASE+path,data=json.dumps(data).encode() if data is not None else None,headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req,timeout=180))
def run():
 source=api('scenario')['scenario'];opts=choices(18);heroes=opts['heroes'];checks=[];seen=set()
 for chunk in [heroes[:4],heroes[4:]]:
  for turn in range(4):
   eq={}
   for h in chunk:
    items=h['equipment'];ids=[items[(turn*2)%len(items)]['data'],items[(turn*2+1)%len(items)]['data']];eq[str(h['data'])]=ids;seen.update(ids)
   s=edit(source,{'op':'full_configuration','townhall':18,'selection':{'heroes':[{'data':h['data']} for h in chunk],'equipment':eq,'guardian':opts['guardians'][turn%3]['data']}})['scenario']
   objects=edit(s,{'op':'full_configuration'})['constraints']['objects'];fields=[]
   for o in objects:
    for field,value in [(o['mode_field'],bool(turn%2)),('aim_angle',(turn+(0 if chunk==heroes[:4] else 4))*o['aim_step']%360)]:
     if not field or (field=='aim_angle' and not o['aim_step']):continue
     s=edit(s,{'op':'mode','group':o['group'],'object_id':o['id'],'field':field,'value':value})['scenario'];fields.append((o['group'],o['id'],field,value))
   api('create',{'scenario':s,'view_only':True});n=api('configuration/native')
   for side in ['attacker','defender']:
    assert n[side]['hero_upgrade']==s[side]['hero_upgrade'],(side,n[side]['hero_upgrade'],s[side]['hero_upgrade'])
   for key in ['character_item_upgrades','character_item_equipped_characters','character_item_equipped_slots']:
    expected=dict(zip(s['attacker'][key][::2],s['attacker'][key][1::2]));rows=n['attacker'][key];actual={r.get('id',r.get('f')):r.get('cnt',r.get('s')) for r in rows};assert actual==expected,(key,actual,expected)
   for group,ident,field,value in fields:
    obj=next(o for o in n['village'][group] if o['id']==ident);assert obj.get(field,False if field!='aim_angle' else 0)==value,(obj,field,value)
   th=next(o for o in n['village']['buildings'] if o['data']==1000001);assert th['m_currentGuardians_0']==opts['guardians'][turn%3]['data']
   checks.append({'heroes':[h['data'] for h in chunk],'equipment':eq,'native_defense_fields':len(fields),'turn':turn});print('Native equipment/modes',len(checks),'passed',flush=True)
 assert seen=={e['data'] for h in heroes for e in h['equipment']}
 out={'passed':True,'equipment_types':len(seen),'scenes':checks,'multi_gear_tower_both_modes':True,'native_guardians_checked':3,'scope':'Original equipment levels/slots/owners and defense mode/angle serialization, not every equipment combat effect'};(ROOT/'android-runtime/configuration-audit/native-fields.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'passed':True,'equipment_types':len(seen),'native_scenes':len(checks)}),flush=True)
if __name__=='__main__':run()
