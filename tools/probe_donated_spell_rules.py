"""Query original generic combat-item donation functions for spell data."""
import json,hashlib
from pathlib import Path
from tools.host_bionic_service import HostBionicService
from coc_battle import HeadlessBattle
from original_data_catalog import catalog
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'native-engine-research/international-18.647.5'
def main():
 ids=list(catalog('spells'));castles=len(catalog('buildings')[1000014]['rows'])
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service) as battle:
  battle.reset(json.loads((OUT/'th11-clan-war.json').read_text()));r=battle.runtime
  script=r.session.create_script('''const b=Process.getModuleByName('libg.so').base;
  const lookup=new NativeFunction(b.add(0xe875b0),'pointer',['int','int','int']);
  const eligible=new NativeFunction(b.add(0xe80290),'bool',['pointer']);
  const minimum=new NativeFunction(b.add(0xe80660),'int',['pointer']);
  const maximum=new NativeFunction(b.add(0xe80500),'int',['pointer','int']);
  rpc.exports={query(ids,n){return ids.map(id=>{const p=lookup(id,25,76);if(p.isNull())throw Error('Missing spell '+id);return {id,can_donate:eligible(p),min_level0:minimum(p),max_level0_by_castle:Array.from({length:n},(_,i)=>maximum(p,i))};});}};''');script.load();rows=script.exports_sync.query(ids,castles)
  for row in rows:
   assert all(0<=v<len(catalog('spells')[row['id']]['rows']) for v in row['max_level0_by_castle'])
   assert row['max_level0_by_castle']==sorted(row['max_level0_by_castle'])
  result=dict(apk_version='18.647.5',asset_version='18.647.3',castle_argument_verified=True,source='Same original generic combat-item eligibility/min/max functions as character donation rules; spell lookup uses original spell-command loader type range25..76.',source_entries=dict(lookup='0xe875b0',max='0xe80500',min='0xe80660',can_donate='0xe80290'),units=rows,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
  path=OUT/'native-spell-donation-limits.json';path.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
