"""Start an ART component with the original APK on its real class path."""
import argparse
import json
import shlex
import subprocess
import time
import uuid
from pathlib import Path
from engine_runtime import ROOT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT / "android-runtime/current-art-component.json")
    args=parser.parse_args()
    adb = [str(ROOT / 'android-runtime/sdk/platform-tools/adb'), '-s', 'emulator-5580']
    apk = subprocess.check_output(adb + ['shell', 'pm', 'path', 'com.supercell.clashofclans'], text=True).strip().removeprefix('package:')
    if not apk.startswith('/data/app/') or '\n' in apk:
        raise RuntimeError('Expected installed original APK path')
    logpath = '/data/local/tmp/coc-native/art-apk-host-' + uuid.uuid4().hex + '.log'
    command = ('env ' + shlex.quote('CLASSPATH=/data/local/tmp/coc-native/classes.dex:' + apk)
               + ' LD_LIBRARY_PATH=/data/local/tmp/coc-native/lib app_process /system/bin OfflineBattleHost > '
               + logpath + ' 2>&1 </dev/null &')
    subprocess.run(adb + ['shell', command], check=True)
    for _ in range(100):
        log = subprocess.check_output(adb + ['shell', 'cat', logpath], text=True)
        if 'ORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED' in log:
            fields = dict(s.split('=', 1) for s in log.splitlines() if '=' in s)
            result = {'pid': int(fields['HOST_PID']), 'window': fields['NATIVE_WINDOW'],
                      'base': fields['ORIGINAL_LIBG_BASE'], 'original_apk': apk, 'log': log}
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2))
            print(json.dumps(result, indent=2))
            return
        time.sleep(0.1)
    raise RuntimeError(log)


if __name__ == '__main__':
    main()
