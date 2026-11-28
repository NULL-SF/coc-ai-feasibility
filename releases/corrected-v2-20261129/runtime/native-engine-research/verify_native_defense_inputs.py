"""Original loaders/serializers round-trip modes, aim and defender inputs."""
import json,sys,hashlib
from engine_runtime import ROOT,OUT
sys.path.insert(0,str(ROOT))
from coc_battle import HeadlessBattle
from defense_configuration import edit

def run():
 s=json.loads((OUT/'th11-original-controls.json').read_text());checks=[]
 for group,data,field,values in [('buildings',1000021,'attack_mode',[False,True]),('buildings',1000027,'attack_mode',[False,True]),('traps',12000008,'air_mode',[False,True]),('buildings',1000028,'aim_angle',[45,315])]:
  for obj,value in zip([o for o in s['layout'][group] if o['data']==data],values):
   s=edit(s,{'op':'mode','group':group,'object_id':obj['id'],'field':field,'value':value})['scenario'];checks.append({'id':obj['id'],'data':data,'field':field,'value':value})
 s=edit(s,{'op':'hero_level','data':28000000,'level':30})['scenario']
 s=edit(s,{'op':'reinforcements','units':[{'id':4000000,'lvl':0,'cnt':10}]})['scenario']
 with HeadlessBattle(backend='android') as b:
  b.reset(s);r=b.runtime
  reader=r.session.create_script(r"""
  rpc.exports={objects(address){const level=ptr(address),m=level.add(0x68).readPointer(),out=[];for(const kind of [0,4]){const a=m.add(kind*8).readPointer(),n=a.add(12).readS32();for(let i=0;i<n;i++){const p=a.readPointer().add(i*8).readPointer();out.push({id:p.add(0x30).readS32(),pointer:p.toString(),attack:kind===0?p.add(0x40).readPointer().toString():null});}}return out;}}
  """);reader.load();objects={o['id']:o for o in reader.exports_sync.objects(hex(b.env.level))};report=[]
  for c in checks:
   obj=objects[c['id']];value=r.parse_json({})
   if c['field']=='air_mode':r.call(0xf3cef0,int(obj['pointer'],16),value,0)
   else:r.call(0xf55630,int(obj['attack'],16),value)
   node=r.call(0x1139130 if c['field']=='aim_angle' else 0x1139160,value,r.string(c['field']),1)
   assert node,('Original save omitted field',c)
   actual=int.from_bytes(r.mem_read(node+0x10,4),'little',signed=True) if c['field']=='aim_angle' else bool(r.mem_read(node+8,1)[0])
   assert actual==c['value'],(c,actual)
   report.append(dict(c,native_saved=actual))
  hero_data=r.call(0xe875b0,28000000,27,27)
  native_hero_level=r.call(0xd53db0,b.env.defender,hero_data)+1
  assert native_hero_level==30,native_hero_level
  inventory=r.read64(b.env.defender+0x1c8)
  count=int.from_bytes(r.mem_read(inventory+12,4),'little',signed=True)
  native_units=[]
  for i in range(count):
   row=r.read64(r.read64(inventory)+i*8);data=r.read64(row)
   native_units.append({'id':int.from_bytes(r.mem_read(data+24,4),'little',signed=True),
    'lvl':int.from_bytes(r.mem_read(row+8,4),'little',signed=True),
    'cnt':int.from_bytes(r.mem_read(row+12,4),'little',signed=True)})
  assert native_units==s['defender']['alliance_units'],native_units
  # Detailed defense birth depends on original defender hero spawn timing; the
  # load/save verification here proves configured fields, not all mechanisms.
  result={'passed':True,'official_client_reference':False,'roundtrips':report,'defender_units':s['defender']['alliance_units'],'native_hero_level':native_hero_level,'native_defender_units':native_units,'native_stage_absent':r.read64(r.base+0x195c078)==0}
  result['source_sha256']={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['native-engine-research/defense_configuration.py','native-engine-research/extended_scenario.py','native-engine-research/extended_battle_inputs.py']}
  (ROOT/'android-runtime/native-defense-input-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':run()
