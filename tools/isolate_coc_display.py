"""Keep this project's display services on their configured reserved CPUs."""
import os
from pathlib import Path


def isolate_display(cpus):
    cpus=set(cpus);records=[]
    if not cpus:return records
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():continue
        try:
            argv=(process/'cmdline').read_bytes().split(b'\0');argv=[a.decode(errors='replace') for a in argv if a]
            if not argv:continue
            scripts={Path(a).name for a in argv[1:3]}
            server='serve_original_battle.py' in scripts and '--port' in argv and argv[argv.index('--port')+1]=='8766'
            launcher='start_reference_emulator.py' in scripts
            emulator=Path(argv[0]).name.startswith('qemu-system-') and '-avd' in argv and argv[argv.index('-avd')+1]=='CocReference'
            if not (server or launcher or emulator):continue
            count=0
            for thread in (process/'task').iterdir():
                try:os.sched_setaffinity(int(thread.name),cpus);count+=1
                except ProcessLookupError:pass
            records.append(dict(pid=int(process.name),threads=count,cpus=sorted(cpus)))
        except (FileNotFoundError,ProcessLookupError,PermissionError,IndexError):continue
    return records
