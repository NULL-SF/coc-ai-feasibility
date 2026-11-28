"""Full32-army drafting: skip unused initial legacy observation construction."""
import argparse
from copy import deepcopy
import json,time,statistics
from pathlib import Path
import torch
from training.entity_set_policy import EntitySetPolicy
from training.layout_tasks import task_from_record,training_case
from training.spatial_draft import DraftBuilder,sample_plans

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--catalog',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False);cfg=saved['config'];catalog=json.loads(a.catalog.read_text())
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False
 model=EntitySetPolicy(native_positions=cfg['native_positions'],layers=cfg['entity_layers'],query_chunk=cfg['entity_query_chunk']).to('cuda:0')
 original=DraftBuilder.__init__;rows=[]
 try:
  for panel in range(2):
   cases=[training_case(catalog,saved['cursor']+panel*4+i,seed=cfg['seed']) for i in range(4)];tasks=[]
   for i,c in enumerate(cases):
    s,_=task_from_record(c,230000+saved['cursor']+panel*4+i)
    s.update(policy_entity_set_draft=True,policy_entity_set_current=True,policy_input_encoding='typed-entities-v1',policy_native_positions=cfg['native_positions'],policy_position_subdivisions=cfg['position_subdivisions'],policy_wait_ticks=cfg['wait_ticks'])
    tasks.extend((deepcopy(s),deepcopy(c['profile'])) for _ in range(8))
   reference=None;reference_lp=None
   order=(False,False,True,True,False) if panel==0 else (True,True,False,False,True)
   for index,compact in enumerate(order):
    def initialize(self,*args,**kw):kw['compact_input']=compact;original(self,*args,**kw)
    DraftBuilder.__init__=initialize
    model.load_state_dict(saved['model']);torch.manual_seed(45000+panel);torch.cuda.synchronize(0)
    began=time.perf_counter();drafted=sample_plans(model.draft,tasks);torch.cuda.synchronize(0);elapsed=time.perf_counter()-began
    plans=[plan for plan,_ in drafted];lp=[step['log_prob'] for _,ds in drafted for step in ds]
    if reference is None:reference=plans;reference_lp=lp
    assert plans==reference,'Army plan changed'
    error=max(abs(x-y) for x,y in zip(lp,reference_lp));assert len(lp)==len(reference_lp) and error<1e-4
    row=dict(panel=panel,warmup=index==0,compact=compact,seconds=elapsed,decisions=len(lp),identical_plans=True,max_log_prob_difference=error)
    rows.append(row);print(json.dumps(row),flush=True)
 finally:DraftBuilder.__init__=original
 summary=[dict(compact=v,seconds=statistics.mean(r['seconds'] for r in rows if not r['warmup'] and r['compact']==v)) for v in (False,True)]
 report=dict(checkpoint_version=saved['version'],trials=rows,summary=summary,time_reduction=1-summary[1]['seconds']/summary[0]['seconds'],selected_window=64,
  scope='Two four-village panels, 8 independent drafts each; same frozen checkpoint and RNG reset; opposite-order ABBA, warmup excluded. Both variants retain prior per-step legacy cleanup; difference is only initial observer grid/config/property construction. No four-GPU inference or compute-window retuning.')
 a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'summary':summary,'time_reduction':report['time_reduction']}),flush=True)
if __name__=='__main__':main()
