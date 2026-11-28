"""Own a separate Android Activity host while testing unchanged HUD/SDK entry points."""
import json
import os
import subprocess
import time
from engine_runtime import ROOT, OUT
from serve_original_battle import Battle
from probe_first_battle import SCENARIO
from probe_original_hud_owner import probe_hud_owner


def main():
    adb=[str(ROOT/'android-runtime/sdk/platform-tools/adb'),'-s','emulator-5580']
    package='research.coc.offline'
    base='/data/user/0/'+package+'/files/'
    battle=Battle()
    report={'host':'real Android Activity; separate research package', 'official_client_reference':False}
    try:
        subprocess.run(adb+['shell','am','force-stop',package],check=True,capture_output=True)
        subprocess.run(adb+['shell','rm','-f',base+'host.log'],check=True,capture_output=True)
        subprocess.run(adb+['shell','am','start','-n',package+'/.OfflineBattleActivity'],check=True,capture_output=True)
        log=''
        for _ in range(100):
            result=subprocess.run(adb+['shell','cat',base+'host.log'],capture_output=True,text=True)
            log=result.stdout
            if 'ORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED' in log:break
            if 'DLOPEN_ERROR' in log:raise RuntimeError(log)
            time.sleep(.1)
        else:raise RuntimeError('Activity component did not initialize: '+log)
        fields=dict(s.split('=',1) for s in log.splitlines() if '=' in s)
        metadata={'pid':int(fields['HOST_PID']),'window':fields['NATIVE_WINDOW']}
        report['component']=metadata
        # Populate only this research application's own storage. Preserve SELinux.
        uid=subprocess.check_output(adb+['shell','stat','-c','%u',base],text=True).strip()
        if not uid.isdigit() or int(uid)<10000:raise RuntimeError('Unexpected research application UID')
        subprocess.run(adb+['shell','cp','-R','/data/local/tmp/coc-native/assets',base],check=True)
        subprocess.run(adb+['shell','chown','-R',uid+':'+uid,base+'assets'],check=True)
        subprocess.run(adb+['shell','restorecon','-R',base+'assets'],check=True)
        os.environ['COC_COMPONENT_ASSET_ROOT']=base+'assets/'
        scenario=json.loads((OUT/'matrix/manifest.json').read_text())['cases'][0]
        scenario['layout']=SCENARIO
        battle.create(scenario,component_metadata=metadata)
        report['hud']=probe_hud_owner(battle)
    except Exception as exc:
        report['error']=str(exc)
    finally:
        battle.stop()
        subprocess.run(adb+['shell','am','force-stop',package],capture_output=True)
        (ROOT/'android-runtime/activity-hud-probe.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='hud'},indent=2),flush=True)


if __name__=='__main__':main()
