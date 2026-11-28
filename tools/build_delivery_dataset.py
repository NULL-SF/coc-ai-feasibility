"""Verify bundled raw sources and materialize the fixed delivery benchmark; never trains."""
from pathlib import Path
import argparse,hashlib,json,sys,collections,copy
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--rebuild',action='store_true',help='Additionally reconstruct imported scenarios from raw input using frozen code');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 raw=json.loads((ROOT/'datasets/base-layouts/source-files.json').read_text())
 for record in raw['files']:
  path=ROOT/record['path'];assert path.stat().st_size==record['bytes'] and digest(path)==record['sha256'],str(path)
 source=ROOT/'datasets/benchmark/corrected-v2-catalog.json';recipe=json.loads((ROOT/'datasets/benchmark/recipe.json').read_text());assert digest(source)==recipe['catalog_sha256']
 catalog=json.loads(source.read_text());assert catalog==json.loads((ROOT/'releases/current/catalog.json').read_text())
 for name,h in catalog['source_hashes'].items():assert digest(ROOT/name)==h,name
 assignments={r['id']:r for r in recipe['assignment']};assert len(assignments)==431
 groups=collections.defaultdict(list)
 for row in catalog['eligible']:
  ident=row['entry']['id'];assert ident in assignments and row['split']==assignments[ident]['split'];groups[row['family']].append({'id':ident,'split':row['split']})
 overlaps=[{'family':k,'members':v} for k,v in groups.items() if len({x['split'] for x in v})>1]
 assert overlaps==recipe['declared_cross_split_families'],overlaps
 rebuild=None
 if a.rebuild:
  sys.path.insert(0,str(ROOT/'releases/current/runtime'))
  from training.layout_tasks import build_catalog
  rebuilt=build_catalog(a.output/'raw-rebuild');by_id={x['entry']['id']:x for x in rebuilt['eligible']}
  missing=sorted(set(assignments)-set(by_id));extra=sorted(set(by_id)-set(assignments));assert not missing and not extra,{'missing':missing,'extra':extra}
  from extended_scenario import normalize_guardian_fields
  def canonical(s):
   s=copy.deepcopy(s)
   for building in s['layout']['buildings']:
    normalize_guardian_fields(building)
    for key in list(building):
     if key.startswith(('m_currentGuardians_','m_currentGuardiansDraft_')) and building[key] is None:building.pop(key)
   return s
  family_mismatch=[];scenario_changes=[]
  for row in catalog['eligible']:
   ident=row['entry']['id'];new=by_id[ident]
   if new['family']!=row['family']:family_mismatch.append(ident)
   if new['scenario']!=row['scenario']:scenario_changes.append(ident)
   assert canonical(new['scenario'])==canonical(row['scenario']),('Native scenario mismatch',ident)
  assert not family_mismatch,family_mismatch
  rebuild={'all_scenarios_native_projection_equivalent':True,'eligible_ids_match':True,'placement_families_match':True,'current_import_scenarios_different_from_historical':scenario_changes,'raw_rebuilt_summary':rebuilt['summary'],'note':'Raw rebuild is separately saved; frozen catalog remains authoritative for the delivered experiment.'}
 (a.output/'catalog.json').write_bytes(source.read_bytes())
 report={'passed':True,'raw_files_verified':len(raw['files']),'raw_bytes':raw['bytes'],'source_layout_hashes_verified':len(catalog['source_hashes']),'catalog_sha256':digest(source),'summary':catalog['summary'],'cross_split_families':overlaps,'independent_test_split':False,'raw_rebuild':rebuild,'training_started':False}
 (a.output/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('raw_rebuild','summary')},ensure_ascii=False))
if __name__=='__main__':main()
