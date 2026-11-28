"""Real native spatial rollouts; exact actor inputs retained at each decision."""
import gzip
import json
import time
import numpy as np
from coc_battle.dataset import EpisodeWriter
from coc_battle.spatial import SpatialObserver,native_actions,KINDS
from coc_battle.rewards import score,interval_reward


def jsonable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {k:jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [jsonable(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    return value


def episode(env,scenario,profile,plan,model,*,version,directory,greedy=False,label='train'):
    began=time.monotonic();env.reset(scenario,attack_options=profile,army_plan=plan)
    observer=SpatialObserver(env.initial_scenario,profile)
    writer=EpisodeWriter(directory,env,policy_version=f'spatial-{version}',visibility='player-observable')
    writer.manifest.update(actor_features='coc-spatial-input-v1',architecture='spatial-entity-cnn-gru',
                           observation_journal='policy-inputs.jsonl.gz')
    stream=gzip.open(writer.path/'policy-inputs.jsonl.gz','wt',compresslevel=1)
    hidden=None;steps=[];previous=0;rejected=0;counts={k:0 for k in KINDS};active_wait=0;idle_intervals=0
    try:
        while not env.frame['ended']:
            native=env.policy_state();before=env.frame
            obs=observer.build(before,native,previous_ticks=previous)
            if len(obs['resources'])==1 and steps:
                ticks=min(240,scenario.get('max_steps',16000)-before['step'])
                if ticks<=0:raise RuntimeError('Native termination budget exceeded')
                batch=env.advance(ticks,[])
                reward=interval_reward(before,env.frame);dt=env.frame['step']-before['step']
                steps[-1]['reward']+=reward;steps[-1]['ticks']+=dt
                steps[-1]['terminated']=env.frame['ended']
                writer.append(batch,decisions=[dict(kind='forced_wait',policy_decision=False,reward=reward,ticks=dt)])
                observer.record(batch['commands']);previous+=dt;idle_intervals+=1
                continue
            action,logp,value,hidden=model.act(obs,hidden,greedy=greedy)
            resource=obs['resources'][action['resource']];kind=resource['kind'];counts[kind]+=1
            if kind=='wait' and len(obs['resources'])>1:active_wait+=1
            commands=native_actions(obs,action)
            ticks=8 if len(obs['resources'])>1 else 240
            ticks=min(ticks,scenario.get('max_steps',16000)-before['step'])
            if ticks<=0:
                writer.finish(terminated=False,truncated=True,reason='training_budget')
                raise RuntimeError('Spatial episode exceeded native termination budget')
            # Keep exact visible inputs including all overlapping rows; no padding truncation.
            stream.write(json.dumps(jsonable(dict(step=before['step'],observation=obs,action=action)),separators=(',',':'))+'\n')
            batch=env.advance(ticks,commands)
            observer.record(batch['commands'],dict(kind=kind,**action))
            dt=env.frame['step']-before['step'];reward=interval_reward(before,env.frame)
            row=dict(observation=obs,action=action,log_prob=logp,value=value,ticks=dt,reward=reward,terminated=env.frame['ended'])
            steps.append(row)
            writer.append(batch,decisions=[dict(policy_decision=True,**{k:v for k,v in row.items() if k!='observation'}|dict(native_actions=commands,kind=kind))])
            rejected+=sum(c['result']!=0 for c in batch['commands']);previous=dt
        writer.finish(terminated=True)
    finally:stream.close()
    if abs(sum(s['reward'] for s in steps)-score(env.frame))>1e-7:raise RuntimeError('Reward sum mismatch')
    return dict(policy_version=version,steps=steps,score=score(env.frame),damage=env.frame['destruction'],
        ticks=env.frame['step'],decisions=len(steps),rejected_commands=rejected,action_counts=counts,
        active_wait_decisions=active_wait,episode_id=env.episode_id,journal_directory=str(writer.path),
        wall_seconds=time.monotonic()-began,label=label,idle_intervals=idle_intervals)
