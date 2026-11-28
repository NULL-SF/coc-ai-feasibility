from pathlib import Path
import json,hashlib
from policy import load_policy
root=Path(__file__).resolve().parent
manifest=json.loads((root/'release.json').read_text())
checked=0
for name,digest in manifest['sha256'].items():
    p=root/name
    if name.startswith('checkpoints/') and not p.exists():continue
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
    checked+=1
model=load_policy('cpu')
assert sum(p.numel() for p in model.parameters())==2444067
print(json.dumps({'loaded':True,'parameters':2444067,'files_checked':checked,'scope':'Packaged hashes and strict CPU model load; no new training'}))
