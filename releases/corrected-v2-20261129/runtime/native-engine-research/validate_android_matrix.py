"""Validate saved cross-runtime evidence and its recorded source provenance."""
import gzip
import hashlib
import json
from pathlib import Path
from engine_runtime import OUT

def main():
    summary=json.loads((OUT/'android-matrix/summary.json').read_text())
    checks=[]
    def check(name,passed):checks.append({'check':name,'passed':bool(passed)})
    check('all 48 requested cases finished',summary['complete'] and summary['full_48_case_matrix'] and len(summary['cases'])==48)
    for name,expected in summary['source_hashes'].items():
        check('recorded source unchanged: '+name,hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==expected)
    total=0
    for case in summary['cases']:
        name=case['id'];reference=OUT/'matrix'/f'{name}.run1.json.gz'
        check(name+': historical trace hash',hashlib.sha256(reference.read_bytes()).hexdigest()==case['reference_trace_sha256'])
        with gzip.open(reference,'rt') as stream:expected=json.load(stream)
        with gzip.open(OUT/f'android-{name}-comparison.json.gz','rt') as stream:actual=json.load(stream)
        check(name+': saved full frames equal',actual['frames']==expected['frames'] and not actual['error'])
        check(name+': case report consistent',case['all_frames_equal'] and case['frames_compared']==len(actual['frames']))
        state=json.loads((OUT/'android-matrix'/f'{name}.initialization.json').read_text())
        check(name+': original resource initialization',state['stage']=='ready' and len(state['reference_passes'])==236 and len(state['csv_tables'])==119 and len(state['packed_indexes'])==6)
        check(name+': original startup clock and seed preserved',not state['rng_startup_condition']['clock_or_seed_patched'])
        total+=len(actual['frames'])
    result={'all_passed':all(x['passed'] for x in checks),'cases':len(summary['cases']),'frames':total,'checks':checks,
            'official_client_reference':False,
            'limits':['Historical Unicorn trace source hashes were not captured at creation.',
                      'Android command return codes are not separately observed; original checksum and extracted state are compared.',
                      'Both component paths use bundled assets and custom scenarios; no complete official-client battle oracle.',
                      'Battle validation uses original NullContext; the GLES probe validates context/surface creation only.',
                      '48 representative scenarios do not cover all mechanics or combinations.']}
    (OUT/'android-matrix/evidence-validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))
    if not result['all_passed']:raise SystemExit(1)

if __name__=='__main__':main()
