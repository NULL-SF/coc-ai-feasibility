"""Shared-backbone native PPO with larger batches and fixed validation tasks."""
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
from coc_battle import HeadlessBattle
from .curriculum import make_task,army_from_choice
from .spatial_draft import sample_plan
from .shared_rollout import episode
from .spatial_rollout import jsonable
from .shared_learner import SharedPPOLearner
from .spatial_models import SharedSpatialPolicy
from .models import parameter_vector
from .run import ROOT,write_json
import gzip

SCHEMA='coc-shared-spatial-checkpoint-v2-native-extent'

def task(index,*,split='train',budget=6):
    orient=index%4;level=1+(index//4)%2
    if split=='train':
        dx=(-1,0,1)[(index//8)%3];dy=(-1,0,1)[(index//24)%3]
    elif split=='validation':dx,dy=((2,0),(-2,0),(0,2),(0,-2))[(index//8)%4]
    else:dx,dy=((2,2),(-2,2),(2,-2),(-2,-2))[(index//8)%4]
    s,p=make_task(orientation=orient,budget=budget,level=level)
    for o in s['layout']['buildings']:o['x']+=dx;o['y']+=dy
    s['id']=f'shared-{split}-{index}'
    return s,p


def train(config,output,*,device='auto',resume=None,stop_after_updates=None):
    device=resolve_model_device(device)
    torch.set_num_threads(1);torch.manual_seed(config['seed']);random.seed(config['seed'])
    output.mkdir(parents=True,exist_ok=True)
    if (output/'metrics.jsonl').exists() and resume is None:raise ValueError('Choose a new output or resume')
    model=SharedSpatialPolicy().to(device)
    learner=SharedPPOLearner(model,learning_rate=config['learning_rate'],backbone_learning_rate=config['backbone_learning_rate'],
        epochs=config['ppo_epochs'],minibatch_episodes=config['minibatch_episodes'],entropy=config['entropy'])
    cursor=0;total=0;train_tasks=0;before=None;best=None;streak=0;history=[]
    initial=parameter_vector(model)
    if resume:
        state=torch.load(resume,map_location='cpu',weights_only=False)
        if state['schema']!=SCHEMA or state['config']!=config:raise ValueError('Checkpoint/config mismatch')
        model.load_state_dict(state['model']);learner.optimizer.load_state_dict(state['optimizer']);learner.version=state['version']
        cursor=state['cursor'];total=state['episodes'];train_tasks=state['train_tasks'];before=state['before'];best=state['best'];streak=state['streak'];history=state['history'];initial=state['initial']
        torch.set_rng_state(state['cpu_rng']);random.setstate(state['python_rng'])
        if device.type=='cuda' and state.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
    sources=list((ROOT/'training').glob('*.py'))+list((ROOT/'coc_battle').glob('*.py'))
    manifest=dict(architecture='shared-spatial-backbone-two-phase-heads',parameters=model.parameter_counts(),
        device=str(device),gpu_name=torch.cuda.get_device_name(device) if device.type=='cuda' else None,torch=torch.__version__,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        batch=dict(warmup_battles=config['warmup_batch'],joint_unique_plans=config['batch_plans'],repeats=config['draft_repeats'],
                   joint_battles=config['batch_plans']*config['draft_repeats'],minibatch_episodes=config['minibatch_episodes']),
        reward='native destruction only; no placement heuristic or demonstration labels',
        validation='32 fixed shifted layouts and fixed policy RNG seeds; separate corner-shift test')
    write_json(output/'manifest.json',manifest);write_json(output/'config.json',config)
    stream=(output/'metrics.jsonl').open('a',buffering=1);began=time.monotonic()
    def event(kind,**kw):
        line=json.dumps(dict(event=kind,elapsed_seconds=time.monotonic()-began,**kw));stream.write(line+'\n');print(line,flush=True)
    def checkpoint(next_cursor,name='latest.pt'):
        state=dict(schema=SCHEMA,config=config,model=model.state_dict(),optimizer=learner.optimizer.state_dict(),version=learner.version,
            cursor=next_cursor,episodes=total,train_tasks=train_tasks,before=before,best=best,streak=streak,history=history,initial=initial,
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
            python_rng=random.getstate(),manifest=manifest)
        torch.save(state,output/(name+'.tmp'));(output/(name+'.tmp')).replace(output/name)
    def sample(env,s,p,plan,label,greedy=False):
        nonlocal total
        e=episode(env,s,p,plan,model.combat,version=learner.version,directory=output/'episodes',greedy=greedy,label=label)
        total+=1;event('episode',**{k:v for k,v in e.items() if k!='steps'});return e
    def evaluate(env,label,split='validation',count=None,greedy=False):
        cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else None;py=random.getstate()
        results=[]
        try:
            for i in range(count or config['evaluation_episodes']):
                torch.manual_seed((70000 if split=='validation' else 90000)+i);random.seed(1000+i)
                s,p=task(i,split=split,budget=config['budget']);plan,_=sample_plan(model.draft,s,p,greedy=greedy)
                e=sample(env,s,p,plan,label,greedy)
                results.append(dict(index=i,damage=e['damage'],plan=plan,active_wait=e['active_wait_decisions']))
        finally:
            torch.set_rng_state(cpu);random.setstate(py)
            if device.type=='cuda':torch.cuda.set_rng_state_all(cuda)
        result=dict(version=learner.version,split=split,mode='greedy' if greedy else 'sampled',
            mean_damage=sum(r['damage'] for r in results)/len(results),
            full_destruction_rate=sum(r['damage']==100 for r in results)/len(results),episodes=results)
        write_json(output/(label+'.json'),result);event('evaluation',label=label,**{k:v for k,v in result.items() if k!='episodes'});return result
    try:
        with HeadlessBattle(policy_observer=True,reuse_runtime=True,max_resident_episodes=config['max_resident_episodes']) as env:
            if before is None:
                before=evaluate(env,'evaluation-before');best=before['mean_damage'];checkpoint(cursor,'initial.pt');checkpoint(cursor)
            for update in range(cursor,config['max_updates']):
                warmup=update<config['warmup_updates'];entries=[];plans=config['warmup_batch'] if warmup else config['batch_plans']
                event('batch_start',update=update,phase='combat-warmup' if warmup else 'joint',unique_plans=plans,
                      physical_battles=plans*(1 if warmup else config['draft_repeats']))
                for i in range(plans):
                    s,p=task(train_tasks,budget=config['budget']);train_tasks+=1
                    if warmup:plan=army_from_choice(random.randrange(7),p);draft_steps=None
                    else:plan,draft_steps=sample_plan(model.draft,s,p)
                    repeats=[sample(env,s,p,plan,'warmup' if warmup else 'joint-train') for _ in range(1 if warmup else config['draft_repeats'])]
                    if draft_steps:
                        draft_steps[-1]['reward']=sum(e['score'] for e in repeats)/len(repeats)
                        with gzip.open(output/'draft-trajectories.jsonl.gz','at',compresslevel=1) as ds:
                            ds.write(json.dumps(jsonable(dict(version=learner.version,plan=plan,steps=draft_steps,rewards=[e['score'] for e in repeats])),separators=(',',':'))+'\n')
                    for e in repeats:
                        entries.append(dict(version=learner.version,draft=draft_steps or [],combat=e['steps']))
                stats=learner.update(entries);event('update',update=update,phase='warmup' if warmup else 'joint',**stats)
                if not warmup and (update+1-config['warmup_updates'])%config['evaluate_every']==0:
                    result=evaluate(env,f'evaluation-update-{update+1:03d}');history.append(dict(update=update+1,**{k:v for k,v in result.items() if k!='episodes'}))
                    if result['mean_damage']>best:
                        best=result['mean_damage'];checkpoint(update+1,'best.pt')
                    target=max(config['target_damage'],before['mean_damage']+config['target_gain'])
                    streak=streak+1 if result['mean_damage']>=target else 0
                    if streak>=config['success_streak']:
                        test=evaluate(env,'evaluation-test',split='test')
                        if test['mean_damage']>=config['test_target']:
                            checkpoint(update+1);checkpoint(update+1,'successful.pt')
                            result=dict(status='clear_improvement',passed=True,episodes=total,updates=learner.version,
                                before=before['mean_damage'],after=history[-1]['mean_damage'],gain=history[-1]['mean_damage']-before['mean_damage'],
                                test=test['mean_damage'],parameters=model.parameter_counts(),batch=manifest['batch'],
                                parameter_delta=float((parameter_vector(model)-initial).norm()),history=history,wall_seconds=time.monotonic()-began)
                            write_json(output/'summary.json',result);event('complete',**result);return result
                        streak=0
                checkpoint(update+1)
                write_json(output/'summary.json',dict(status='training',updates=learner.version,episodes=total,before=before['mean_damage'],best=best,history=history))
                if stop_after_updates and update+1-cursor>=stop_after_updates:return dict(status='checkpointed',updates=learner.version,episodes=total)
        return dict(status='needs_more_training',updates=learner.version,episodes=total,best=best)
    finally:stream.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/shared_training.json');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',type=Path);p.add_argument('--device',default='auto');p.add_argument('--stop-after-updates',type=int)
    a=p.parse_args();train(json.loads(a.config.read_text()),a.output,device=a.device,resume=a.resume,stop_after_updates=a.stop_after_updates)
if __name__=='__main__':main()
