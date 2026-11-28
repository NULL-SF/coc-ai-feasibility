"""Check delivery prerequisites without starting a simulator or training."""
from pathlib import Path
import importlib,platform,shutil,json,subprocess,sys,os
root=Path(__file__).resolve().parents[1];checks={}
checks['linux_x86_64']=sys.platform=='linux' and platform.machine()=='x86_64'
checks['python_3_11']=sys.version_info[:2]==(3,11)
for module in ('torch','numpy','frida','unicorn','elftools','capstone','psutil','PIL'):
 try:importlib.import_module(module);checks['import_'+module]=True
 except Exception as e:checks['import_'+module]=str(e)
for command in ('bwrap','nsenter','tar','gzip'):checks[command]=bool(shutil.which(command))
for name in ('android-runtime/host-bionic/system','android-runtime/reference-assets','apk-samples/international-18.647.5.apk','releases/current/checkpoints/policy.pt','releases/current/runtime/native-engine-research/international-18.647.5/resource-table-order.json'):
 checks[name]=(root/name).exists()
if checks['bwrap']:
 test=subprocess.run(['bwrap','--unshare-user','--unshare-net','--ro-bind','/','/','--','/bin/true'],capture_output=True,text=True)
 checks['user_and_network_namespaces']=True if test.returncode==0 else test.stderr.strip()
passed=all(v is True for v in checks.values())
print(json.dumps({'passed':passed,'checks':checks,'optional_android_kvm':os.access('/dev/kvm',os.R_OK|os.W_OK),'training_started':False},ensure_ascii=False,indent=2));sys.exit(0 if passed else 1)
