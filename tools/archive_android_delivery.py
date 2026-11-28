"""Archive the stopped Android AVD, SDK/NDK, APK and Android host sources."""
from pathlib import Path
import subprocess,hashlib,json,time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/corrected-v2-20261129'
PATHS=['android-runtime/avd','android-runtime/sdk','android-runtime/ndk','android-runtime/activity-host','android-runtime/apk-host-tools','android-runtime/art-host','android-runtime/android_native_host','android-runtime/android_render_host','android-runtime/android-api-stubs.jar','apk-samples/international-18.647.5.apk']
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 assert not subprocess.run(['pgrep','-f','[q]emu-system.*-avd'],capture_output=True).stdout,'Stop emulator before archiving'
 archive=OUT/'android-development.tar.gz';assert not archive.exists()
 partial=archive.with_suffix('.gz.partial')
 subprocess.run(['tar','--sparse','--exclude=*.lock','--exclude=*.lock/*','-I','gzip -1','-cf',str(partial),*PATHS],cwd=ROOT,check=True)
 partial.replace(archive)
 h=hashlib.sha256()
 with archive.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 manifest={'created_at':time.time(),'archive':archive.name,'bytes':archive.stat().st_size,'sha256':h.hexdigest(),'roots':PATHS,'excluded':'Transient *.lock entries only. Android ADB private keys outside this project are not archived.','restore':'Extract at project root. Set ANDROID_HOME=$PWD/android-runtime/sdk and ANDROID_AVD_HOME=$PWD/android-runtime/avd; update absolute path= entries in avd/*.ini and sdk/AVD paths in config.ini when moving machines.','verification':'tar gzip stream and member listing checked; archived Android VM not boot tested.'}
 subprocess.run(['tar','-tzf',str(archive)],stdout=subprocess.DEVNULL,check=True)
 parts=[]
 if archive.stat().st_size>1900*1024**2:
  with archive.open('rb') as source:
   index=0
   while True:
    block=source.read(8388608)
    if not block:break
    part=OUT/(archive.name+'.part'+str(index).zfill(3));part_hash=hashlib.sha256();remaining=1900*1024**2
    with part.open('wb') as dest:
     while block:
      dest.write(block);part_hash.update(block);remaining-=len(block)
      if remaining==0:break
      block=source.read(min(8388608,remaining))
    parts.append({'name':part.name,'bytes':part.stat().st_size,'sha256':part_hash.hexdigest()});index+=1
  manifest['upload_parts']=parts
  manifest['reassemble']='cat android-development.tar.gz.part* > android-development.tar.gz'
 (OUT/'android-development-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 with (OUT/'SHA256SUMS').open('a') as f:
  f.write(h.hexdigest()+'  '+archive.name+'\n')
  for part in parts:f.write(part['sha256']+'  '+part['name']+'\n')
 print(json.dumps(manifest,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
