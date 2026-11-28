"""Observe original vector normalization in real battle and compare GPU results."""
import argparse,gzip,json,time
from pathlib import Path
import numpy as np
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.layout_tasks import task_from_record


SCRIPT=r'''
const base=Process.getModuleByName('libg.so').base;
rpc.exports={snapshot(level){level=ptr(level);const rows=[];
 for(let village=0;village<2;village++){
  const manager=level.add(0x68+8*village).readPointer();if(manager.isNull())continue;
  for(let kind=0;kind<11;kind++){
   const a=manager.add(8*kind).readPointer();if(a.isNull())continue;const n=a.add(12).readS32();if(n<0||n>12000)throw Error('Entity count bounds');
   for(let i=0;i<n;i++){
    const p=a.readPointer().add(i*8).readPointer();if(p.isNull())continue;const v=p.readPointer(),methods={};
    for(const offset of [0x88,0x90,0x98,0xa0,0xa8,0xb0,0xc0,0xc8,0xe0,0x110])methods[offset.toString(16)]=v.add(offset).readPointer().sub(base).toString();
    rows.push({id:p.add(0x30).readS32(),manager_kind:kind,village,methods});
   }
  }
 }
 return rows;
}};
'''

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cuda:3');args=parser.parse_args();torch.cuda.set_device(torch.device(args.device));root=Path('runs/layout-exploration-20261116');out=Path('runs/gpu-engine-prototype-20261117');out.mkdir(parents=True,exist_ok=True)
    fixture=torch.load(root/'feedforward-replay-native-fixture.pt',map_location='cpu',weights_only=False);e=fixture['outcomes'][0];catalog=json.loads((root/'catalog.json').read_text());row=next(r for r in catalog['eligible'] if r['entry']['id']==e['layout_id']);scenario,profile=task_from_record(row,94000);assert profile==e['profile'];journal=[]
    with HostBionicService() as service,HeadlessBattle(backend='host-bionic',host_service=service,policy_observer=True,reuse_runtime=True) as env:
        env.reset(scenario,attack_options=profile,army_plan=e['plan'])
        dump=Path('native-engine-research/international-18.647.5/libg-init-memory.bin').read_bytes()
        for start,end in [(0x113c8f0,0x113c95b),(0x113c1d0,0x113c363)]:
            assert env.runtime.mem_read(env.runtime.base+start,end-start)==dump[start:end]
        script=env.runtime.session.create_script(SCRIPT);script.load();initial=script.exports_sync.snapshot(hex(env.env.level))
        for interval in e['journal']:
            if env.frame['ended'] or env.frame['step']>=512:break
            assert env.frame['step']==interval['step']
            commands=[{k:v for k,v in c.items() if k in ('kind','data','x','y','level','offset')} for c in interval['commands']]
            result=env.advance(min(interval['ticks'],512-env.frame['step']),commands,endpoint_only=True);assert all(c['result']==0 for c in result['commands']);journal.append(dict(step=interval['step'],commands=commands))
        final=script.exports_sync.snapshot(hex(env.env.level));script.unload();ticks=env.frame['step']
    functions={}
    for row in initial+final:
        for method,address in row['methods'].items():
            functions.setdefault(address,set()).add(method)
    report=dict(timestamp=time.time(),scope='Observed entity virtual method pointers only; no virtual query execution or GPU port claimed.',layout_id=e['layout_id'],native_ticks=ticks,initial=initial,final=final,functions={k:sorted(v) for k,v in functions.items()})
    (out/'entity-query-dispatch.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(initial_entities=len(initial),final_entities=len(final),unique_methods=len(functions),functions=report['functions'])),flush=True)
if __name__=='__main__':main()
