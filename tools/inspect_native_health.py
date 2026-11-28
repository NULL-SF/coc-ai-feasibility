"""Recover the original health-component dispatch without modifying gameplay."""
import json,time
from pathlib import Path
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record


def main():
 root=Path('runs/layout-exploration-20261116');out=Path('runs/gpu-engine-implementation-20261117');out.mkdir(exist_ok=True)
 e=torch.load(root/'feedforward-replay-native-fixture.pt',map_location='cpu',weights_only=False)['outcomes'][0]
 catalog=json.loads((root/'catalog.json').read_text());record=next(r for r in catalog['eligible'] if r['entry']['id']==e['layout_id']);scenario,profile=task_from_record(record,94000)
 with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
  env.reset(scenario,attack_options=profile,army_plan=e['plan']);r=env.runtime
  methods={hex(offset):hex(r.read64(r.base+0x1862e50+offset)-r.base) for offset in range(0,0x180,8)}
  actual={address:r.mem_read(r.base+int(address,16),64).hex() for address in methods.values() if 0<int(address,16)<0x17d0000}
 result=dict(timestamp=time.time(),health_vtable='0x1862e50',methods=methods,function_bytes=actual,scope='Original health component vtable pointers and code bytes; no game rules changed')
 (out/'health-dispatch.json').write_text(json.dumps(result,indent=2));print(json.dumps(methods,indent=2),flush=True)
if __name__=='__main__':main()
