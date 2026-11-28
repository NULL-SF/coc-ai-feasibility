"""Configure local runtime-resource links for the GitHub source export; starts nothing."""
from pathlib import Path
import argparse,os,json
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets-root',type=Path,default=ROOT);a=p.parse_args();assets=a.assets_root.resolve()
runtime=ROOT/'releases/corrected-v2-20261129/runtime'
# Support host-service tools, whose project root resolves outside the runtime.
for name in ('android-runtime','apk-samples'):
 target=assets/name;link=ROOT/name
 if target.exists() and link!=target:
  if link.is_symlink():
   if link.resolve()!=target.resolve():raise SystemExit('Existing root link differs: '+str(link))
  elif link.exists():raise SystemExit('Refusing to replace root directory: '+str(link))
  else:link.symlink_to(os.path.relpath(target,link.parent))
links={name:assets/name for name in ('android-runtime','apk-samples')}
links.update({'native-engine-research/'+name:assets/'native-engine-research'/name for name in ('international-18.647.5','libserver','offline-platform','activity-host','diagnostics')})
links.update({name:ROOT/name for name in ('tools','tests','visualization','datasets','frontend')})
links['runs']=ROOT/'runs'
created=[];missing=[]
for name,target in links.items():
 if name=='runs':target.mkdir(exist_ok=True)
 if not target.exists():missing.append(str(target));continue
 link=runtime/name
 if link.is_symlink():
  if link.resolve()!=target.resolve():raise SystemExit('Existing link differs: '+str(link))
 elif link.exists():raise SystemExit('Refusing to replace existing directory: '+str(link))
 else:link.symlink_to(os.path.relpath(target,link.parent));created.append(name)
default_monitor=ROOT/'visualization/delivery-monitor'
monitor_link=ROOT/'visualization/unified-training-data'
if default_monitor.is_dir() and not monitor_link.exists() and not monitor_link.is_symlink():monitor_link.symlink_to('delivery-monitor')
print(json.dumps({'created':created,'missing_external_directories':missing,'training_started':False},indent=2))

if missing:raise SystemExit(1)
