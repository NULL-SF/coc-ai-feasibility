"""Independent process resets, exact per-subtick comparison, explicit failures."""
import concurrent.futures
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path
from engine_runtime import OUT

MATRIX=OUT/'matrix'


def read(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return json.load(stream)


def verify_pair(case):
    results=[]
    for repeat in (1,2):
        path=MATRIX/(case['id']+f'.run{repeat}.json.gz')
        if not path.exists():
            process=subprocess.run([sys.executable,str(Path(__file__).with_name('run_battle_case.py')),
                                    str(MATRIX/'scenarios'/(case['id']+'.json')),str(path)],capture_output=True,text=True)
            if not path.exists():return {'id':case['id'],'title':case['title'],'passed':False,'error':process.stderr[-3000:]}
        results.append(read(path))
    a,b=results
    mismatch=next((i for i,(x,y) in enumerate(zip(a['frame_hashes'],b['frame_hashes'])) if x!=y),None)
    same=(mismatch is None and len(a['frame_hashes'])==len(b['frame_hashes']) and a['commands']==b['commands'])
    accepted=[x for x in a['commands'] if x['result']==0]
    rejected=[x for x in a['commands'] if x['result']!=0]
    expected=(not accepted and len(rejected)==len(case['actions'])) if case['expected']=='reject' else (a['completed_battle'] and len(accepted)==len(case['actions']))
    positive_hp={}
    for frame in a['frames']:
        for entity in frame['entities']:
            if entity['kind']==1 and 'max_hp_raw' in entity:
                positive_hp.setdefault(str(entity['data']),entity['max_hp_raw'])
    return {'id':case['id'],'title':case['title'],'expected':case['expected'],
            'passed':same and expected and not a['error'] and not b['error'],
            'per_frame_equal':same,'first_mismatch':mismatch,'frames_compared':len(a['frames']),
            'native_checksum_equal': [f['native_checksum'] for f in a['frames']]==[f['native_checksum'] for f in b['frames']],
            'completed_battle':a['completed_battle'],'final_step':a.get('final_step'),'destruction':a.get('final_destruction'),
            'successful_commands':len(accepted),'rejected_commands':rejected,'queued_count':a.get('queued_count'),
            'trace_sha256':a.get('trace_sha256'),'error':a['error'] or b['error'],
            'observed_spawn_max_hp_raw':positive_hp,'wall_seconds':[a['wall_seconds'],b['wall_seconds']]}


def main():
    manifest=json.loads((MATRIX/'manifest.json').read_text())
    rows=[];began=time.monotonic()
    def save():
        result={'scope':manifest['comparison'],'official_reference_validated':False,'repetitions':2,
                'expected_cases':len(manifest['cases']),'completed_cases':len(rows),'complete':len(rows)==len(manifest['cases']),
                'passed_cases':sum(x['passed'] for x in rows),'all_passed':all(x['passed'] for x in rows),
                'wall_seconds':time.monotonic()-began,'cases':sorted(rows,key=lambda x:x['id'])}
        (MATRIX/'validation-summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        tasks={pool.submit(verify_pair,case):case for case in manifest['cases']}
        for future in concurrent.futures.as_completed(tasks):
            row=future.result();rows.append(row);save()
            print(len(rows),row['id'],'PASS' if row['passed'] else 'FAIL',row.get('error') or '',flush=True)
    save()

if __name__=='__main__':main()
