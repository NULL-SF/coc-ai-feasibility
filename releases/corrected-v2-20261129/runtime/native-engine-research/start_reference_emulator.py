"""Launch an isolated AOSP reference VM with original Android runtime and GLES."""
import os
import argparse
import pathlib
import subprocess

ROOT=pathlib.Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--gpu', choices=['host', 'swiftshader'], default='host')
parser.add_argument('--display', default=os.environ.get('DISPLAY', ':9'))
args=parser.parse_args()
if not os.access('/dev/kvm',os.R_OK|os.W_OK):
    parser.error('KVM read/write access is required; refusing silent CPU emulation fallback')
if args.gpu=='host' and not pathlib.Path('/tmp/.X11-unix/X'+args.display.split(':')[-1].split('.')[0]).exists():
    parser.error(f'Hardware rendering display {args.display} is unavailable; start the project Xorg display first')
RUNTIME=ROOT/'android-runtime';SDK=RUNTIME/'sdk';AVDS=RUNTIME/'avd';AVD=AVDS/'CocReference.avd'
AVD.mkdir(parents=True,exist_ok=True)
(AVDS/'CocReference.ini').write_text(f'avd.ini.encoding=UTF-8\npath={AVD}\ntarget=android-30\n')
values={'AvdId':'CocReference','PlayStore.enabled':'false','abi.type':'x86_64','hw.cpu.arch':'x86_64',
        'hw.cpu.ncore':'4','hw.ramSize':'3072','disk.dataPartition.size':'6144M',
        'image.sysdir.1':str(SDK/'system-images/android-30/default/x86_64')+'/',
        'hw.gpu.enabled':'yes','hw.gpu.mode':args.gpu,'hw.lcd.width':'1280','hw.lcd.height':'720',
        'hw.lcd.density':'240','hw.keyboard':'yes','hw.audioInput':'no','hw.audioOutput':'no',
        'hw.mainKeys':'no','hw.sensors.orientation':'yes','showDeviceFrame':'no','tag.id':'default','tag.display':'Default'}
(AVD/'config.ini').write_text(''.join(f'{k}={v}\n' for k,v in values.items()))
environment=dict(os.environ,DISPLAY=args.display,ANDROID_SDK_ROOT=str(SDK),ANDROID_AVD_HOME=str(AVDS),ANDROID_USER_HOME=str(RUNTIME/'user'))
command=[str(SDK/'emulator/emulator'),'-avd','CocReference','-ports','5580,5581',
         '-no-window','-accel','on','-gpu',args.gpu,'-no-audio','-no-boot-anim','-no-metrics',
         '-no-snapshot','-feature','-Vulkan','-verbose']
print('Starting isolated reference VM; log: android-runtime/emulator.log',flush=True)
with (RUNTIME/'emulator.log').open('ab',buffering=0) as log:
    subprocess.run(command,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
