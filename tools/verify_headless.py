"""Exercise public no-render API against every historical baseline/TH11 tick."""
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(90)
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from coc_battle import HeadlessBattle
from coc_battle._legacy import ROOT
from engine_runtime import OUT
from probe_first_battle import SCENARIO

def run(policy_observer=False):
    result={'passed':False,'official_client_reference':False,'cycles':[]}
    cases=[json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0],json.loads((OUT/'th11-comprehensive.json').read_text())]
    cases[0]['layout']=SCENARIO
    refs=[OUT/'matrix/baseline.run1.json.gz',ROOT/'android-runtime/th11-loaded-headless-full.json.gz']
    for scenario,path in zip(cases,refs):
        t=time.monotonic()
        expected=json.load(gzip.open(path,'rt'))['frames']
        with HeadlessBattle(policy_observer=policy_observer, backend='android') as env:
            print('RESET',scenario['id'],flush=True)
            first=env.reset(scenario)
            print('RUN',scenario['id'],flush=True)
            assert first['state']==expected[0]
            assert not any(n in sys.modules for n in ['serve_original_battle','native_scene_session','render_original_scene','live_video_transport'])
            frames=[first['state']]
            while not frames[-1]['ended']:
                start=frames[-1]['step'];n=min(120,len(expected)-1-start);assert n>0
                out=env.advance(n,[dict(a,offset=a['step']-start) for a in scenario['actions'] if start<=a['step']<start+n])
                frames.extend(out['frames'])
            assert frames==expected, next((i for i,(a,b) in enumerate(zip(frames,expected)) if a!=b),'length mismatch')
            modules=env.runtime.session.create_script("rpc.exports={names(){return Process.enumerateModules().map(m=>m.name);}};")
            modules.load();names=modules.exports_sync.names();modules.unload()
            assert 'liboffline_art_host.so' not in names
            assert env.runtime.read64(env.runtime.base+0x195c078)==0  # No Stage.
            assert not any('emulation' in n.lower() or 'jpeg_transport' in n for n in names)
            # libg's Android dependencies link libEGL/libGLES even in NullContext;
            # linked system libraries are not evidence of a created GPU context.
            try:env.advance(1,episode_id='stale')
            except ValueError:pass
            else:raise AssertionError('stale episode accepted')
            row={'case':scenario['id'],'frames_equal':len(frames),'null_renderer_no_stage_or_gpu_driver':True,'seconds':time.monotonic()-t,'command_results':len(env.command_log)}
            result['cycles'].append(row);print(json.dumps(row),flush=True)
    result['passed']=True
    result['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'coc_battle').glob('*.py')}
    (ROOT/('android-runtime/spatial-audit/headless-regression.json' if policy_observer else 'android-runtime/headless-api-verification.json')).write_text(json.dumps(result,indent=2)+'\n')
    print('HEADLESS_API_PASSED',flush=True)
if __name__=='__main__':run('--policy-observer' in sys.argv)
