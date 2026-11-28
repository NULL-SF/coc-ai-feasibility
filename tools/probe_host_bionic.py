"""Try the untouched APK component with original Bionic in a rootless mount namespace."""
import json,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/'android-runtime/host-bionic'

def command(executable='/data/local/tmp/coc-native/android_native_host',arguments=None,*,component_binary=None,ipc_root=None):
    args=['bwrap','--unshare-user','--unshare-net','--uid','0','--gid','0','--die-with-parent']
    for source,target in [(STAGE/'system','/system'),(STAGE/'apex','/apex'),(STAGE/'extra','/extra'),
        (ROOT/'apk-samples/extracted/international-18.647.5/lib/x86_64','/data/local/tmp/coc-native/lib'),
        (Path(component_binary) if component_binary else ROOT/'android-runtime/android_native_host','/data/local/tmp/coc-native/android_native_host'),
        (ROOT/'android-runtime/reference-assets','/data/local/tmp/coc-native/assets'),
        (ROOT/'android-runtime/downloads/frida-server-17.26.2-android-x86_64','/component/frida-server')]:
        args+=['--ro-bind',str(source),target]
    ipc_root=Path(ipc_root) if ipc_root else STAGE/'ipc'
    ipc_root.mkdir(exist_ok=True,parents=True)
    args+=['--bind',str(ipc_root),'/ipc']
    args+=['--proc','/proc','--dev','/dev','--ro-bind',str(STAGE/'properties'),'/dev/__properties__','--tmpfs','/tmp','--setenv','LD_LIBRARY_PATH',
        '/apex/com.android.runtime/lib64/bionic:/apex/com.android.runtime/lib64:/apex/com.android.art/lib64:/extra/lib64:/system/lib64:/data/local/tmp/coc-native/lib',
        executable]
    return args+(arguments if arguments is not None else ['/data/local/tmp/coc-native/lib/libg.so'])

def main():
    (STAGE/'extra/lib64').mkdir(parents=True,exist_ok=True);mapping={};adb=[str(ROOT/'android-runtime/sdk/platform-tools/adb'),'-s','emulator-5580']
    for _ in range(40):
        result=subprocess.run(['timeout','4',*command()],capture_output=True,text=True)
        print(result.stdout+result.stderr,flush=True)
        if 'ORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED' in result.stdout:
            (STAGE/'probe.json').write_text(json.dumps(dict(stage='original_library_loaded',dependencies=mapping),indent=2));return
        missing=re.search(r'library "([^"]+)" not found',result.stdout+result.stderr)
        if not missing:raise RuntimeError('Loader failed beyond a missing library')
        name=missing[1];found=subprocess.check_output(adb+['shell','find','/apex','/system','-name',name],text=True)
        choices=[p for p in found.splitlines() if '/lib64/' in p and '@' not in p]
        if not choices:raise RuntimeError('Original guest dependency not found: '+name)
        path=choices[0];target=STAGE/'extra/lib64'/name
        if target.exists():raise RuntimeError('Dependency still unresolved: '+name)
        subprocess.run(adb+['pull',path,str(target)],capture_output=True,check=True);mapping[name]=path
    raise RuntimeError('Dependency bound reached')
if __name__=='__main__':main()
