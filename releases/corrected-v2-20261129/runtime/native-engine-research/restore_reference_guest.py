"""Restore offline-only guest rules and loopback Frida after reference VM reboot."""
import subprocess,time
adb='android-runtime/sdk/platform-tools/adb';prefix=[adb,'-s','emulator-5580']
def call(args,**kw):return subprocess.run(prefix+args,check=True,timeout=30,**kw)
for _ in range(90):
 try:
  boot=subprocess.check_output(prefix+['shell','getprop','sys.boot_completed'],timeout=3,text=True,stderr=subprocess.DEVNULL).strip()
  if boot=='1':break
 except Exception:pass
 time.sleep(1)
else:raise RuntimeError('Android boot timeout')
call(['root']);time.sleep(1);call(['wait-for-device'])
# Guest offline isolation: loopback communication only, on both IP families.
for tool in ['iptables','ip6tables']:
 call(['shell',f'{tool} -F OUTPUT; {tool} -A OUTPUT -o lo -j ACCEPT; {tool} -P OUTPUT DROP'])
frida_running = subprocess.run(prefix+['shell','pidof','coc-frida-server'], stdout=subprocess.DEVNULL).returncode == 0
if not frida_running:
 call(['shell','/data/local/tmp/coc-frida-server','-D','-l','127.0.0.1:27042'])
call(['forward','tcp:27043','tcp:27042'])
call(['shell','dumpsys','SurfaceFlinger'],stdout=open('android-runtime/hardware-gpu-surfaceflinger.txt','w'))
print('Guest offline and Frida forwarded',flush=True)
