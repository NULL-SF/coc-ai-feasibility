"""Continue an identical policy/optimizer into an extended convergence budget."""
import hashlib,json,shutil
from pathlib import Path
import torch

STOP_KEYS={'minimum_updates','patience','minimum_gain','evaluate_every','continue_from_run'}

def initialize(directory):
    directory=Path(directory);config=json.loads((directory/'config.json').read_text())
    source=directory.parent/config['continue_from_run']
    if (directory/'latest.pt').exists():return
    if not (source/'summary.json').exists():raise RuntimeError(f'Continuation source is not finished: {source}')
    old=json.loads((source/'config.json').read_text())
    if {k:v for k,v in old.items() if k not in STOP_KEYS}!={k:v for k,v in config.items() if k not in STOP_KEYS}:
        raise ValueError('Continuation cannot change model, optimizer, sampling or action configuration')
    lineage=dict(source_run=source.name,source_checkpoints={},initialization_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for name in ('initial.pt','best.pt','latest.pt'):
        path=source/name
        if not path.exists():continue
        state=torch.load(path,map_location='cpu',weights_only=False)
        assert state['config']==old
        state['config']=config
        state['continued_from']=dict(run=source.name,checkpoint=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        temporary=directory/(name+'.tmp');torch.save(state,temporary)
        if name!='latest.pt':temporary.replace(directory/name)
        lineage['source_checkpoints'][name]=state['continued_from']['sha256']
    for name in ('metrics.jsonl','episodes.jsonl.gz'):
        if (source/name).exists():
            temporary=directory/(name+'.tmp')
            if name=='metrics.jsonl':
                with (source/name).open() as inp,temporary.open('w') as out:
                    for line in inp:
                        try:event=json.loads(line)
                        except json.JSONDecodeError:continue
                        event['continued_history']=True;event['origin_run']=source.name
                        out.write(json.dumps(event)+'\n')
            else:shutil.copyfile(source/name,temporary)
            temporary.replace(directory/name)
    (directory/'continuation-lineage.json').write_text(json.dumps(lineage,indent=2))
    (directory/'latest.pt.tmp').replace(directory/'latest.pt')
