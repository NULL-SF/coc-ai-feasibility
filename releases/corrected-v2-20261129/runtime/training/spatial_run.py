"""GPU training of the map/entity policy with native episodes and frozen stages."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import time
import torch
from coc_battle.compute import resolve_model_device
from coc_battle import HeadlessBattle, build_draft_context
from coc_battle.spatial import SpatialObserver,SCHEMA,CHANNELS,SIZE,vocabulary
from .curriculum import make_task,army_from_choice
from .spatial_models import SpatialActorCritic
from .spatial_learner import SpatialPPOLearner
from .spatial_rollout import episode, jsonable
from .spatial_draft import sample_plan
import gzip
import shutil
from .models import parameter_vector
from .run import write_json,ROOT


def train(config,output,*,device='auto',resume=None,stop_after_updates=None):
    device=resolve_model_device(device)
    torch.set_num_threads(1);torch.manual_seed(config['seed']);random.seed(config['seed'])
    output.mkdir(parents=True,exist_ok=True)
    if (output/'metrics.jsonl').exists() and resume is None:raise ValueError('Output already exists; resume or choose new directory')
    dm=SpatialActorCritic().to(device);cm=SpatialActorCritic().to(device)
    draft=SpatialPPOLearner(dm,learning_rate=config['learning_rate'],epochs=config['ppo_epochs'])
    combat=SpatialPPOLearner(cm,learning_rate=config['learning_rate'],epochs=config['ppo_epochs'])
    schedule=['combat']*config['warmup_updates']+['draft']*config['draft_updates']
    schedule += [k for _ in range(config['alternating_cycles']) for k in ('combat','draft')]
    initial={'draft':parameter_vector(dm),'combat':parameter_vector(cm)};cursor=0;total=0;before=None
    if resume:
        cp=torch.load(resume,map_location='cpu',weights_only=False)
        if cp['schema']!='coc-spatial-checkpoint-v3-native-extent' or cp['config']!=config:raise ValueError('Incompatible checkpoint')
        for key,model,learner in [('draft',dm,draft),('combat',cm,combat)]:
            model.load_state_dict(cp[key]);learner.optimizer.load_state_dict(cp[key+'_optimizer']);learner.version=cp[key+'_version']
        cursor=cp['cursor'];total=cp['episodes'];initial=cp['initial'];before=cp['evaluation_before']
        torch.set_rng_state(cp['cpu_rng']);random.setstate(cp['python_rng'])
        if device.type=='cuda' and cp.get('cuda_rng'):torch.cuda.set_rng_state_all(cp['cuda_rng'])
    source_paths=list((ROOT/'coc_battle').glob('*.py'))+list((ROOT/'training').glob('*.py'))
    manifest=dict(schema=SCHEMA,device=str(device),gpu_name=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        torch_version=torch.__version__,channels=list(CHANNELS),grid_size=[SIZE,SIZE],vocabulary=vocabulary(),
        parameters=dict(draft=sum(p.numel() for p in dm.parameters()),combat=sum(p.numel() for p in cm.parameters())),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        scope='native two-troop curriculum; autoregressive legal army planning, full-cell deployment, learned counts and waiting',schedule=schedule)
    write_json(output/'manifest.json',manifest);write_json(output/'config.json',config)
    stream=(output/'metrics.jsonl').open('a',buffering=1);began=time.monotonic()
    def event(kind,**kw):
        r=dict(event=kind,elapsed_seconds=time.monotonic()-began,**kw);line=json.dumps(r);stream.write(line+'\n');print(line,flush=True)
    def save(cursor):
        cp=dict(schema='coc-spatial-checkpoint-v3-native-extent',config=config,draft=dm.state_dict(),combat=cm.state_dict(),
            draft_optimizer=draft.optimizer.state_dict(),combat_optimizer=combat.optimizer.state_dict(),
            draft_version=draft.version,combat_version=combat.version,cursor=cursor,episodes=total,initial=initial,
            evaluation_before=before,cpu_rng=torch.get_rng_state(),python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,manifest=manifest)
        torch.save(cp,output/'latest.pt.tmp');(output/'latest.pt.tmp').replace(output/'latest.pt')
        shutil.copyfile(output/'latest.pt',output/f'checkpoint-stage-{cursor:03d}.pt')
    def task(index,evaluation=False):
        return make_task(orientation=index%4 if evaluation else index%2,budget=config['budget'],level=1 if evaluation else 1+(index//2)%2)
    def sample(env,s,p,plan,label,greedy=False):
        nonlocal total
        e=episode(env,s,p,plan,cm,version=combat.version,directory=output/'episodes',greedy=greedy,label=label)
        total+=1;event('episode',**{k:v for k,v in e.items() if k!='steps'});return e
    def evaluate(env,label):
        results=[]
        for i in range(config['evaluation_episodes']):
            s,p=task(i,True);plan,_=sample_plan(dm,s,p,greedy=config.get('evaluation_greedy',False))
            results.append(sample(env,s,p,plan,label,config.get('evaluation_greedy',False))['damage'])
        result=dict(mode='greedy' if config.get('evaluation_greedy',False) else 'sampled',damage=results,mean_damage=sum(results)/len(results));write_json(output/(label+'.json'),result);return result
    try:
        with HeadlessBattle(policy_observer=True,reuse_runtime=True,max_resident_episodes=config['max_resident_episodes']) as env:
            if before is None:before=evaluate(env,'evaluation-before');save(cursor)
            completed=0
            for stage in range(cursor,len(schedule)):
                phase=schedule[stage];trajectories=[];frozen_model=cm if phase=='draft' else dm;frozen=parameter_vector(frozen_model)
                event('stage_start',stage=stage,phase=phase)
                for i in range(config['episodes_per_update']):
                    s,p=task(stage*config['episodes_per_update']+i);obs=SpatialObserver(s,p).build(phase='draft')
                    if phase=='combat':
                        plan=army_from_choice(random.randrange(7),p) if stage<config['warmup_updates'] else sample_plan(dm,s,p)[0]
                        trajectories.append(sample(env,s,p,plan,'combat-train'))
                    else:
                        plan,draft_steps=sample_plan(dm,s,p)
                        scores=[sample(env,s,p,plan,'draft-train')['score'] for _ in range(config['draft_repeats'])]
                        draft_steps[-1]['reward']=sum(scores)/len(scores)
                        trajectories.append(dict(policy_version=draft.version,steps=draft_steps))
                        with gzip.open(output/'draft-trajectories.jsonl.gz','at',compresslevel=1) as ds:
                            ds.write(json.dumps(jsonable(dict(draft_version=draft.version,combat_version=combat.version,plan=plan,steps=draft_steps,repeat_scores=scores)),separators=(',',':'))+'\n')
                learner=draft if phase=='draft' else combat
                update=learner.update(trajectories)
                if not torch.equal(frozen,parameter_vector(frozen_model)):raise RuntimeError('Frozen policy changed')
                if update['parameter_delta_norm']<=0:raise RuntimeError('No parameter update')
                event('update',phase=phase,stage=stage,frozen_other_policy=True,**update);save(stage+1);completed+=1
                if stop_after_updates and completed>=stop_after_updates:
                    result=dict(status='checkpointed',episodes=total,cursor=stage+1);write_json(output/'summary.json',result);return result
            after=evaluate(env,'evaluation-after');save(len(schedule))
        loaded=SpatialActorCritic().to(device);loaded.load_state_dict(torch.load(output/'latest.pt',map_location='cpu',weights_only=False)['combat'])
        # Compare recurrent features, map features and value on the same device.
        s,p=task(0);obs=SpatialObserver(s,p).build(phase='draft')
        with torch.no_grad():
            a=cm.encode(obs);b=loaded.encode(obs);identical=all(torch.equal(x,y) for x,y in zip(a,b))
        if not identical:raise RuntimeError('Checkpoint reload differs')
        result=dict(status='complete',passed=True,episodes=total,draft_updates=draft.version,combat_updates=combat.version,
            device=str(device),parameters=manifest['parameters'],evaluation_before=before,evaluation_after=after,
            draft_delta=float((parameter_vector(dm)-initial['draft']).norm()),combat_delta=float((parameter_vector(cm)-initial['combat']).norm()),
            checkpoint_reload_identical=identical,wall_seconds=time.monotonic()-began)
        write_json(output/'summary.json',result);event('complete',**result);return result
    finally:stream.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/spatial_training.json');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='auto');p.add_argument('--resume',type=Path);p.add_argument('--stop-after-updates',type=int)
    a=p.parse_args();train(json.loads(a.config.read_text()),a.output,device=a.device,resume=a.resume,stop_after_updates=a.stop_after_updates)
if __name__=='__main__':main()
