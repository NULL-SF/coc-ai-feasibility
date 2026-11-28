"""Save full model state and actual CPU/Bionic simulator assets as release attachments."""
from pathlib import Path
import argparse,tarfile,hashlib,json,time,os,stat
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=ROOT/'artifacts/corrected-v2-20261129');a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
 paths=['android-runtime/host-bionic/'+n for n in ('system','apex','extra','properties','host_component','gadget_component')]
 paths+=['apk-samples/international-18.647.5.apk','android-runtime/android_native_host','android-runtime/reference-assets','android-runtime/downloads/frida-server-17.26.2-android-x86_64','apk-samples/extracted/international-18.647.5/lib/x86_64']
 paths+=['native-engine-research/'+n for n in ('international-18.647.5','libserver','offline-platform','activity-host','diagnostics')]
 for n in paths:assert (ROOT/n).exists(),n
 archive=out/'simulator-runtime.tar.gz';assert not archive.exists(),'Archive already exists; do not overwrite attachments'
 records=[]
 with tarfile.open(archive.with_suffix('.gz.partial'),'w:gz',compresslevel=1,dereference=False) as tar:
  for n in paths:
   p=ROOT/n
   tar.add(p,arcname='simulator-assets/'+n,recursive=True)
   candidates=[p] if not p.is_dir() else [Path(base)/name for base,dirs,names in os.walk(p,followlinks=False) for name in names]
   for q in candidates:
    rel=str(q.relative_to(ROOT));mode=q.lstat().st_mode
    if q.is_symlink():records.append({'path':rel,'kind':'symlink','target':os.readlink(q)})
    elif stat.S_ISREG(mode):records.append({'path':rel,'bytes':q.stat().st_size,'sha256':digest(q),'mode':stat.S_IMODE(mode)})
   print('Saved '+n,flush=True)
 archive.with_suffix('.gz.partial').replace(archive)
 release=ROOT/'releases/corrected-v2-20261129';model=out/'model-weights.tar.gz';assert not model.exists()
 config=json.loads((release/'release.json').read_text())
 model_config={k:config[k] for k in ('release','parameters','architecture','precision','tick_unit','wait','validation')};(out/'model-config.json').write_text(json.dumps(model_config,ensure_ascii=False,indent=2)+'\n')
 with tarfile.open(model,'w:gz',compresslevel=1) as tar:
  for name in ('policy.pt','training-final.pt'):tar.add(release/'checkpoints'/name,arcname='releases/corrected-v2-20261129/checkpoints/'+name)
  tar.add(out/'model-config.json',arcname='model-config.json')
 report={'created_at':time.time(),'scope':'Full saved model/checkpoint states and actual Linux x86_64 CPU/Bionic original simulator. Native library/resources,Frida server,Bionic filesystem and input tables included. Android AVD/SDK/NDK not included; original local copies retained. No training started.','simulator_file_count':len(records),'simulator_source_bytes':sum(r.get('bytes',0) for r in records),'simulator_files':records,'archives':{p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in (archive,model)}}
 (out/'bundle-manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 (out/'SHA256SUMS').write_text(''.join(v['sha256']+'  '+k+'\n' for k,v in report['archives'].items()))
 print(json.dumps({'output':str(out),'archives':report['archives'],'files':len(records)}),flush=True)
if __name__=='__main__':main()
