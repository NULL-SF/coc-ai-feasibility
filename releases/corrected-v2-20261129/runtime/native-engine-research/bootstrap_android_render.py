"""Start a fresh owned render component and initialize the original pipeline."""
import json
import subprocess
import sys
import time
from pathlib import Path
from engine_runtime import ROOT
from android_native_bridge import AndroidNativeRuntime

def main():
    adb=ROOT/'android-runtime/sdk/platform-tools/adb';here=Path(__file__).parent
    def command(*args):return subprocess.check_output([str(adb),'-s','emulator-5580',*args],text=True)
    command('forward','tcp:27043','tcp:27042')
    command('shell','env LD_LIBRARY_PATH=/data/local/tmp/coc-native/lib /data/local/tmp/coc-native/android_render_host /data/local/tmp/coc-native/lib/libg.so > /data/local/tmp/coc-native/render-host.log 2>&1 < /dev/null &')
    for _ in range(100):
        log=command('shell','cat /data/local/tmp/coc-native/render-host.log')
        if 'ORIGINAL_DLOPEN_AND_STATIC_INITIALIZERS_RETURNED' in log:break
        time.sleep(0.1)
    else:raise RuntimeError(log)
    fields=dict(line.split('=',1) for line in log.splitlines() if '=' in line)
    pid=int(fields['HOST_PID']);window=fields['NATIVE_WINDOW']
    (ROOT/'android-runtime/current-render-component.json').write_text(json.dumps({'pid':pid,'window':window,'log':log},indent=2))
    print('Original render component',pid,window,flush=True)
    # Keep the observation agent alive across the component probes. GPU work is
    # submitted through the original engine and its own graphics thread.
    keeper=AndroidNativeRuntime(pid)
    subprocess.run([sys.executable,str(here/'initialize_android_engine.py'),str(pid),'--output',str(ROOT/'android-runtime/render-engine-initialization.json')],check=True)
    state=json.loads((ROOT/'android-runtime/render-engine-initialization.json').read_text())
    if state['stage']!='ready':raise RuntimeError(state['error'])
    subprocess.run([sys.executable,str(here/'probe_android_renderer.py'),str(pid),window],check=True)
    subprocess.run([sys.executable,str(here/'register_original_shaders.py'),str(pid)],check=True)
    subprocess.run([sys.executable,str(here/'probe_original_movieclip.py'),str(pid)],check=True)
    subprocess.run([sys.executable,str(here/'read_original_texture.py'),str(pid)],check=True)
    keeper.session.detach()

if __name__=='__main__':main()
