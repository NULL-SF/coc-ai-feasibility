"""Update archived Android AVD paths after moving machines; starts nothing."""
from pathlib import Path
import argparse
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--android-root',type=Path,required=True)
a=ap.parse_args();root=a.android_root.resolve()
assert (root/'sdk').is_dir() and (root/'avd').is_dir(),root
changed=[]
for p in (root/'avd').rglob('*.ini'):
    text=p.read_text();lines=[]
    for line in text.splitlines():
        if line.startswith('path='):
            line='path='+str(root/'avd'/Path(line.split('=',1)[1]).name)
        elif line.startswith('image.sysdir.1=') and '/sdk/' in line:
            line='image.sysdir.1='+str(root/'sdk'/line.split('/sdk/',1)[1])
        elif '/home/kemove/coc-ai-feasibility/android-runtime/' in line:
            line=line.replace('/home/kemove/coc-ai-feasibility/android-runtime/',str(root)+'/')
        lines.append(line)
    new='\n'.join(lines)+'\n'
    if new!=text:p.write_text(new);changed.append(str(p))
print({'updated_files':changed,'ANDROID_HOME':str(root/'sdk'),'ANDROID_AVD_HOME':str(root/'avd'),'emulator_started':False})
