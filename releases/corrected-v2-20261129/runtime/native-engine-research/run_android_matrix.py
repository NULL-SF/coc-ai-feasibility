"""Fresh real Android component process for each historical matrix case."""
import hashlib
import argparse
import concurrent.futures
import json
import pathlib
import subprocess
import sys
import time
from engine_runtime import ROOT,OUT

ADB=ROOT/'android-runtime/sdk/platform-tools/adb'
HERE=pathlib.Path(__file__).resolve().parent

def adb(*args):
    return subprocess.check_output([str(ADB),'-s','emulator-5580',*args],text=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cases',nargs='+')
    parser.add_argument('--jobs',type=int,choices=(1,2,3),default=3);args=parser.parse_args()
    destination=OUT/'android-matrix';destination.mkdir(exist_ok=True)
    report={'official_client_reference':False,'scope':'fresh Android/Bionic original-library component compared to historical Unicorn trace; null rendering; POSIX asset backend',
            'cases':[],'complete':False,'source_hashes':{},'historical_trace_source_hashes_bound':False}
    for name in ['android_native_host.c','android_native_bridge.py','initialize_android_engine.py','compare_android_battle.py','battle_environment.py']:
        report['source_hashes'][name]=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    manifest=json.loads((OUT/'matrix/manifest.json').read_text())
    if args.cases:
        manifest['cases']=[c for c in manifest['cases'] if c['id'] in args.cases]
        if len(manifest['cases'])!=len(set(args.cases)):raise ValueError('Unknown case')
    report['requested_cases']=[c['id'] for c in manifest['cases']]
    report['full_48_case_matrix']=len(manifest['cases'])==48
    report['concurrent_processes']=args.jobs
    report['source_hashes']['run_android_matrix.py']=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    def save():
        report['complete']=len(report['cases'])==len(manifest['cases'])
        report['all_passed']=report['complete'] and all(c.get('all_frames_equal') for c in report['cases'])
        report['total_frames']=sum(c.get('frames_compared',0) for c in report['cases'])
        (destination/'summary.json').write_text(json.dumps(report,indent=2))
    def execute(case):
        pid=None;row={'id':case['id']};start=time.monotonic()
        remote_log='/data/local/tmp/coc-native/matrix-'+case['id']+'.log'
        initialization=destination/f'{case["id"]}.initialization.json'
        row['reference_trace_sha256']=hashlib.sha256((OUT/'matrix'/f'{case["id"]}.run1.json.gz').read_bytes()).hexdigest()
        try:
            adb('shell','env LD_LIBRARY_PATH=/data/local/tmp/coc-native/lib /data/local/tmp/coc-native/android_native_host /data/local/tmp/coc-native/lib/libg.so > '+remote_log+' 2>&1 < /dev/null &')
            for _ in range(100):
                log=adb('shell','cat',remote_log)
                if 'ORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED' in log:break
                time.sleep(0.1)
            if 'ORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED' not in log:
                raise RuntimeError('Original library loading did not finish')
            pid=int(log.split('HOST_PID=')[1].splitlines()[0])
            row['host_log']=log
            with (destination/f'{case["id"]}.log').open('w') as stream:
                subprocess.run([sys.executable,str(HERE/'initialize_android_engine.py'),str(pid),'--output',str(initialization)],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=180)
                state=json.loads(initialization.read_text())
                if state['stage']!='ready':raise RuntimeError(state.get('error'))
                subprocess.run([sys.executable,str(HERE/'compare_android_battle.py'),str(pid),'--case',case['id']],stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=180)
            row.update(json.loads((OUT/f'android-{case["id"]}-comparison-summary.json').read_text()))
        except Exception as exc:row['error']=str(exc)
        finally:
            if pid and row.get('all_frames_equal'):adb('shell','kill',str(pid))
        row['seconds']=time.monotonic()-start
        if not row.get('all_frames_equal'):row['retained_failure_pid']=pid
        return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures=[pool.submit(execute,case) for case in manifest['cases']]
        for future in concurrent.futures.as_completed(futures):
            row=future.result();report['cases'].append(row);save()
            print(len(report['cases']),row['id'],'PASS' if row.get('all_frames_equal') else 'FAIL',row.get('error'),flush=True)
    save()

if __name__=='__main__':main()
