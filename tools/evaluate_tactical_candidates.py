"""Repeated attacks by frozen tactical candidates; no new training seeds."""
import argparse,json,time,gzip
from pathlib import Path
from concurrent.futures import as_completed
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from training.process_rollout import ProcessRollouts
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors')
class EvaluationHead:
 def __init__(self,head,greedy):self.head=head;self.greedy=greedy
 @property
 def device(self):return self.head.device
 def act_batch(self,observations,hidden=None,**kwargs):
  kwargs["greedy"]=self.greedy
  return self.head.act_batch(observations,hidden,**kwargs)

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--candidates',nargs='+',required=True);p.add_argument('--device',default='cuda:2');p.add_argument('--splits',nargs='+',default=['train','validation'],choices=['train','validation','test']);p.add_argument('--catalog',type=Path,default=ROOT/'th11-complete-catalog.json');p.add_argument('--repeats',type=int,default=3);p.add_argument('--greedy',action='store_true');p.add_argument('--workers',type=int,default=20);a=p.parse_args();out=ROOT/a.output;out.mkdir(exist_ok=False)
 torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;records=[r for r in json.loads(a.catalog.read_text())['eligible'] if r['split'] in a.splits];rows=[];start=time.monotonic()
 (out/'protocol.json').write_text(json.dumps(dict(candidates=a.candidates,repeats=a.repeats,greedy=a.greedy,splits=a.splits,catalog=str(a.catalog),split_counts={split:sum(r['split']==split for r in records) for split in a.splits},scope='Frozen checkpoint evaluation; paired action/scenario seeds. No gradient updates or checkpoint selection using test results.'),indent=2))
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True) as env,gzip.open(out/'episodes.jsonl.gz','wt') as journal:
  for candidate in a.candidates:
   state=torch.load(ROOT/candidate,map_location='cpu',weights_only=False);cfg=state['config'];model=SharedSpatialPolicy(recurrent=cfg.get('recurrent',True),map_channels=cfg.get('map_channels',64),residual_blocks=cfg.get('residual_blocks',2),architecture=cfg.get('architecture','baseline'),native_positions=cfg.get('native_positions',False),wait_gate=cfg.get('wait_gate',False),tactical_context=cfg.get('tactical_context',False),tactical_categories=cfg.get('tactical_categories',False),input_encoding=cfg.get('input_encoding','legacy'),memory_architecture=cfg.get('memory_architecture','gru'),memory_context=cfg.get('memory_context',128)).to(a.device).eval();model.load_state_dict(state['model']);fixed=cfg['fixed_attack']
   with ProcessRollouts(EvaluationHead(model.combat,a.greedy),env,workers=a.workers,max_batch=32,wait_seconds=.003,packed_observations=True,packed_trajectories=True,precompute_tactical_context=cfg.get('tactical_context',False)) as pool:
    jobs={}
    for i,item in enumerate(records):
     for repeat in range(a.repeats):
      s,_=task_from_record(item,1180000+i*10+repeat);s['policy_wait_ticks']=cfg.get('wait_ticks', [8]);s['policy_position_subdivisions']=cfg.get('position_subdivisions',1);s['policy_native_positions']=cfg.get('native_positions',False)
      if cfg.get('input_encoding')=='typed-entities-v1':s['policy_input_encoding']='typed-entities-v1'
      rng=torch.Generator(device=a.device).manual_seed(1190000+i*10+repeat).get_state();jobs[pool.submit(s,fixed['profile'],fixed['plan'],version=state['version'],layout_id=item['entry']['id'],label='frozen-tactical-repeated-eval',inference_rng_state=rng)]=(item,repeat)
    for f in as_completed(jobs):
     item,repeat=jobs[f];e,_=f.result();assert not e['rejected_commands'];row=dict(candidate=candidate,split=item['split'],repeat=repeat,layout_id=item['entry']['id'],**{k:e[k] for k in ['stars','damage','score','remaining','decisions']});rows.append(row);journal.write(json.dumps(dict(row=row,episode=e))+'\n');journal.flush();(out/'progress.json').write_text(json.dumps(dict(state='evaluating',candidate=candidate,completed=len(rows),total=len(a.candidates)*len(records)*a.repeats,seconds=time.monotonic()-start)))
   print(candidate,'done',flush=True)
 groups=[]
 for candidate in a.candidates:
  for split in a.splits:
   rr=[r for r in rows if r['candidate']==candidate and r['split']==split];groups.append(dict(candidate=candidate,split=split,cases=len(rr),three_stars=sum(r['stars']==3 for r in rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr),mean_stars=sum(r['stars'] for r in rr)/len(rr),mean_damage=sum(r['damage'] for r in rr)/len(rr),mean_decisions=sum(r['decisions'] for r in rr)/len(rr)))
 (out/'results.json').write_text(json.dumps(rows,indent=2));summary=dict(state='complete',groups=groups,seconds=time.monotonic()-start);(out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'progress.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
