"""Frozen full-TRAIN/validation control diagnosis with identical complete army."""
import gzip,json,time,statistics,os
from pathlib import Path
from concurrent.futures import as_completed
import torch
from coc_battle import HeadlessBattle
from tools.host_bionic_service import HostBionicService
from tools.diagnose_strategy_stages import ControlActor
from training.spatial_models import SharedSpatialPolicy
from training.layout_tasks import task_from_record
from training.process_rollout import ProcessRollouts
ROOT=Path('runs/attack-model-research-20261119-max/fixed-army-anchors');OUT=ROOT/os.environ.get('DIAG_OUT','control-learning-diagnosis')
class TimingGateActor:
    """Frozen-policy causal intervention, never a PPO training trajectory."""
    def __init__(self,model,mode):self.model=model;self.mode=mode;self.device=model.device
    def act_batch(self,observations,hiddens=None,**kwargs):
        outputs=self.model.act_batch(observations,hiddens,**kwargs);result=[]
        for o,(action,lp,value,hidden) in zip(observations,outputs):
            r=o['resources'][action['resource']];elapsed=float(o['global'][2])*180;gate=False
            if r['kind']=='ability' and self.mode in ('ability-gate','both-gate') and elapsed<45:
                heroes=[e for e in o['entities'] if e['team']==0 and e['type_id']==r['type_id'] and e.get('hp') is not None and e.get('max_hp')]
                gate=bool(heroes and heroes[0]['hp']/heroes[0]['max_hp']>.75)
            if r['kind']=='spell' and self.mode in ('spell-gate','both-gate'):
                gate=float(o['global'][3])==0 and elapsed<45
            if gate:
                waits=[(i,r) for i,r in enumerate(o['resources']) if r['kind']=='wait']
                ri,_=min(waits,key=lambda ir:abs(ir[1].get('wait_ticks',8)-32))
                action=dict(resource=ri,count_index=0)
                # lp belongs to the sampled original action. These runs are
                # interventions only and never supplied to a learner.
            result.append((action,lp,value,hidden))
        return result

def save(name,data):
 p=OUT/(name+'.tmp');p.write_text(json.dumps(data,indent=2,ensure_ascii=False));p.replace(OUT/(name+'.json'))
def main():
 OUT.mkdir(exist_ok=False);torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 catalog=json.loads((ROOT/'th11-complete-catalog.json').read_text());records=[x for x in catalog['eligible'] if x['split'] in ('train','validation')]
 protocol=dict(scope='Frozen selected models; all35TRAIN and8validation layouts,3 attacks each, identical complete fixed army. No test layouts or weight updates. Uniform legal-resource random and simple west-entry heuristic are diagnostic controls, not expert ceilings.',arms=os.environ.get('DIAG_MODES','short,multi,random,template').split(','),repeats=int(os.environ.get('DIAG_REPEATS','3')),cases_per_arm=len(records)*int(os.environ.get('DIAG_REPEATS','3')))
 protocol['scope']=f"Frozen selected models; all35TRAIN and8validation layouts, {protocol['repeats']} attacks each per arm, identical complete fixed army. No test layouts or weight updates. Controls and public-state gates diagnose tactics; they are not expert ceilings. Gate-overridden log probabilities must never be used for PPO."
 save('protocol',protocol);rows=[];start=time.monotonic()
 with HostBionicService() as svc,HeadlessBattle(backend='host-bionic',host_service=svc,policy_observer=True,reuse_runtime=True,max_resident_episodes=96) as env,gzip.open(OUT/'episodes.jsonl.gz','wt') as journal:
  for mode in protocol['arms']:
   arm='short' if mode=='short' else 'multi';state=torch.load(ROOT/f'th11-complete-{arm}-wait/best.pt',map_location='cpu',weights_only=False);model=SharedSpatialPolicy(recurrent=True).to('cuda:0').eval();model.load_state_dict(state['model']);fixed=state['config']['fixed_attack'];actor=TimingGateActor(model.combat,mode) if mode.endswith('-gate') else ControlActor(model.combat,'policy' if mode in ('short','multi') else mode)
   with ProcessRollouts(actor,env,workers=24,max_batch=32,wait_seconds=.003,packed_observations=mode not in ('template','ability-gate','spell-gate','both-gate')) as pool:
    jobs={}
    for i,item in enumerate(records):
     for repeat in range(protocol['repeats']):
      s,_=task_from_record(item,610000+i*10+repeat);s['policy_wait_ticks']=state['config'].get('wait_ticks',[8]);rng=torch.Generator(device='cuda:0').manual_seed(620000+i*10+repeat).get_state();f=pool.submit(s,fixed['profile'],fixed['plan'],version=state['version'],layout_id=item['entry']['id'],label='control-diagnosis',inference_rng_state=rng);jobs[f]=(item,repeat)
    for f in as_completed(jobs):
     item,repeat=jobs[f];e,steps=f.result();assert e['rejected_commands']==0
     ability=[];spell=[];positions=[]
     for st in steps:
      o=st['observation'];r=o['resources'][st['action']['resource']];elapsed=float(o['global'][2])*180
      if r['kind']=='ability':
       hero=[v for v in o['entities'] if v['type_id']==r['type_id'] and v['team']==0 and v.get('hp') is not None and v.get('max_hp')]
       ability.append(dict(type=r['type_id'],seconds=elapsed,hp_fraction=hero[0]['hp']/hero[0]['max_hp'] if hero else None))
      if r['kind']=='spell':spell.append(dict(type=r['type_id'],seconds=elapsed,damage_progress=st['reward_progress']))
      if r['kind'] in ('troop','hero','siege','reinforcement') and 'cell' in st['action']:positions.append(st['action']['cell'])
     row=dict(mode=mode,split=item['split'],repeat=repeat,layout_id=item['entry']['id'],**{k:e[k] for k in ['stars','damage','score','remaining','decisions','rejected_commands','action_counts']},abilities=ability,spells=spell,deployment_cells=positions)
     rows.append(row);journal.write(json.dumps(dict(row=row,episode=e))+'\n');journal.flush()
     if mode=='multi' and item['split']=='train' and e['stars']==3 and not (OUT/'success-trajectory.pt').exists():torch.save(dict(steps=steps,episode=e),OUT/'success-trajectory.pt')
     save('progress',dict(state='running',mode=mode,completed=len(rows),total=len(protocol['arms'])*len(records)*protocol['repeats'],elapsed_seconds=time.monotonic()-start))
   print(mode,'complete',flush=True)
 groups=[]
 for mode in protocol['arms']:
  for split in ('train','validation'):
   rr=[r for r in rows if r['mode']==mode and r['split']==split];abilities=[a for r in rr for a in r['abilities']];spells=[s for r in rr for s in r['spells']];hps=[a['hp_fraction'] for a in abilities if a['hp_fraction'] is not None];bylayout={ident:[r for r in rr if r['layout_id']==ident] for ident in {r['layout_id'] for r in rr}}
   groups.append(dict(mode=mode,split=split,cases=len(rr),three_star_rate=sum(r['stars']==3 for r in rr)/len(rr),mean_stars=statistics.mean(r['stars'] for r in rr),mean_damage=statistics.mean(r['damage'] for r in rr),layouts_with_any_three_star=sum(any(r['stars']==3 for r in v) for v in bylayout.values()),layouts=len(bylayout),mean_decisions=statistics.mean(r['decisions'] for r in rr),median_ability_seconds=statistics.median(a['seconds'] for a in abilities) if abilities else None,median_ability_hp_fraction=statistics.median(hps) if hps else None,median_spell_seconds=statistics.median(s['seconds'] for s in spells) if spells else None))
 save('results',rows);summary=dict(state='complete',protocol=protocol,groups=groups,elapsed_seconds=time.monotonic()-start);save('summary',summary);save('progress',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
