"""Create isolated CPU-only training guests without touching CocReference."""
import argparse,json,os,subprocess,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ADB=ROOT/'android-runtime/sdk/platform-tools/adb'
EMULATOR=ROOT/'android-runtime/sdk/emulator/emulator'
AVD=ROOT/'android-runtime/avd'
OUT=ROOT/'android-runtime/training-guests'

def run(serial,args,**kw):
    return subprocess.run([str(ADB),'-s',serial,*args],check=True,capture_output=True,timeout=120,**kw)

def setup(index):
    name=f'CocTrain{index}';port=5582+2*index;serial=f'emulator-{port}';frida_port=27100+index
    directory=AVD/(name+'.avd');directory.mkdir(exist_ok=True,parents=True)
    config=(AVD/'CocReference.avd/config.ini').read_text().replace('AvdId=CocReference',f'AvdId={name}').replace('hw.ramSize=3072','hw.ramSize=4096').replace('hw.lcd.width=1280','hw.lcd.width=320').replace('hw.lcd.height=720','hw.lcd.height=240').replace('hw.gpu.mode=host','hw.gpu.mode=swiftshader_indirect')
    (directory/'config.ini').write_text(config)
    (AVD/(name+'.ini')).write_text(f'avd.ini.encoding=UTF-8\npath={directory}\ntarget=android-30\n')
    OUT.mkdir(exist_ok=True);marker=OUT/(name+'.json')
    devices=subprocess.check_output([str(ADB),'devices'],text=True)
    pid=None;process=None
    if serial+'\tdevice' not in devices:
        env=dict(os.environ,ANDROID_AVD_HOME=str(AVD),ANDROID_SDK_ROOT=str(ROOT/'android-runtime/sdk'))
        with (OUT/(name+'.log')).open('ab') as log:
            process=subprocess.Popen([str(EMULATOR),'-avd',name,'-ports',f'{port},{port+1}','-no-window','-accel','on',
                '-gpu','swiftshader_indirect','-cores','4','-no-audio','-no-boot-anim','-no-metrics','-no-snapshot','-feature','-Vulkan'],
                env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        pid=process.pid
    deadline=time.monotonic()+180
    while time.monotonic()<deadline:
        if process is not None and process.poll() is not None:raise RuntimeError(f'Emulator exited ({process.returncode}); inspect {OUT/(name+".log")}')
        try:
            if run(serial,['shell','getprop','sys.boot_completed']).stdout.strip()==b'1':break
        except subprocess.CalledProcessError:pass
        time.sleep(1)
    else:raise RuntimeError('Training guest did not boot: '+serial)
    run(serial,['root']);run(serial,['wait-for-device'])
    for tool in ('iptables','ip6tables'):
        run(serial,['shell',f'{tool} -F OUTPUT; {tool} -A OUTPUT -o lo -j ACCEPT; {tool} -P OUTPUT DROP'])
    remote='/data/local/tmp/coc-native'
    if not marker.exists():
        run(serial,['shell','mkdir','-p',remote])
        run(serial,['push',str(ROOT/'apk-samples/extracted/international-18.647.5/lib/x86_64'),remote+'/lib'])
        run(serial,['push',str(ROOT/'android-runtime/reference-assets'),remote+'/assets'])
        run(serial,['push',str(ROOT/'android-runtime/android_native_host'),remote+'/android_native_host'])
        run(serial,['push',str(ROOT/'android-runtime/downloads/frida-server-17.26.2-android-x86_64'),'/data/local/tmp/coc-frida-server'])
        run(serial,['shell','chmod','755',remote+'/android_native_host','/data/local/tmp/coc-frida-server'])
    running=subprocess.run([str(ADB),'-s',serial,'shell','pidof','coc-frida-server'],capture_output=True).returncode==0
    if not running:run(serial,['shell','/data/local/tmp/coc-frida-server','-D','-l','127.0.0.1:27042'])
    run(serial,['forward',f'tcp:{frida_port}','tcp:27042'])
    result=dict(index=index,name=name,serial=serial,frida_address=f'127.0.0.1:{frida_port}',emulator_pid=pid,
        cores=4,network='guest loopback only',source='original x86_64 APK libraries and reference assets',state='ready')
    marker.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--indices',nargs='+',type=int,default=[0]);a=p.parse_args()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=5) as executor:results=list(executor.map(setup,a.indices))
    (OUT/'guests.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
