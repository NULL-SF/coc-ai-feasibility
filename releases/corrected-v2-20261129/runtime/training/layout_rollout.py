"""Terminal-only native rollouts, with compact reproducible command journals."""
import time
from coc_battle.spatial import SpatialObserver,native_actions,KINDS


def advance_policy_interval(env,ticks,commands,observer):
    """Long policy waits use ordinary native intervals, without extra decisions."""
    pending=ticks;all_commands=[];result=None
    while pending>0 and not env.frame['ended']:
        before=env.frame['step'];result=env.advance(min(240,pending),commands if result is None else [],endpoint_only=True)
        all_commands.extend(result['commands']);elapsed=env.frame['step']-before
        if elapsed<=0:raise RuntimeError('Native interval did not progress')
        pending-=elapsed
    result=dict(result);result['commands']=all_commands
    return result


def terminal_score(outcome,*,time_bonus=True):
    s=outcome['stars'];d=outcome['destruction'];t=outcome['remaining_native']
    if not outcome['ended'] or not 0<=s<=3 or not 0<=d<=100:
        raise ValueError('Invalid terminal native outcome')
    if s==3 and d!=100:raise ValueError('Native stars/damage inconsistent')
    if s==3 and (t is None or not 0<=t<=180):raise ValueError('Invalid native remaining seconds')
    return 2*s+d/100+(.1*t/180 if time_bonus and s==3 else 0)


def assign_rewards(steps,outcome,mode):
    """Redistribute existing native score, without changing its episode sum."""
    total=terminal_score(outcome,time_bonus=mode!='terminal_no_time')
    if mode in ('terminal','terminal_no_time'):
        for step in steps:step['reward']=0.
        steps[-1]['reward']=total
    elif mode=='event':
        final_progress=2*outcome['stars']+outcome['destruction']/100
        for i,step in enumerate(steps):
            following=steps[i+1]['reward_progress'] if i+1<len(steps) else final_progress
            step['reward']=following-step['reward_progress']
        # Usually zero, but preserve the score contract for nonzero initial progress.
        steps[0]['reward']+=steps[0]['reward_progress']
        steps[-1]['reward']+=total-final_progress
    else:raise ValueError('Unknown reward mode')
    if abs(sum(s['reward'] for s in steps)-total)>1e-8:
        raise RuntimeError('Reward redistribution changed terminal objective')


def episode(env,scenario,profile,plan,model,*,version,layout_id,label,compact_idle=True,batch_idle=True,reward_mode="terminal",greedy=False):
    if reward_mode not in ("terminal","terminal_no_time","event"):raise ValueError("Unknown reward mode")
    began=time.monotonic();timings={};timing_calls={}
    def timed(name,function,*args,**kwargs):
        start=time.perf_counter()
        try:return function(*args,**kwargs)
        finally:
            timings[name]=timings.get(name,0.)+time.perf_counter()-start
            timing_calls[name]=timing_calls.get(name,0)+1
    timed('reset',env.reset,scenario,attack_options=profile,army_plan=plan)
    observer=SpatialObserver(env.initial_scenario,profile,wait_ticks=scenario.get("policy_wait_ticks"))
    hidden=None;steps=[];previous=0;rejected=0;counts={k:0 for k in KINDS};journal=[];idle=0;idle_mode=False
    # Readiness of deployed heroes / siege / castle can change later. Such
    # episodes must keep checking every 8 ticks even if only wait is legal now.
    while not env.frame['ended']:
        before=env.frame
        if compact_idle and idle_mode and batch_idle:
            budget=scenario.get('max_steps',16000)-before['step']
            if budget<=0:raise RuntimeError('Native battle did not terminate within budget')
            result=timed('idle_batch',env.advance_idle,budget)
            for interval in result['intervals']:
                observer.record_motion_frame(interval['before_frame'],interval['revealed'])
                dt=interval['ticks'];steps[-1]['ticks']+=dt;previous+=dt;idle+=1
                observer.record(interval['commands']);rejected+=sum(c['result']!=0 for c in interval['commands'])
                journal.append(dict(step=interval['before'],ticks=dt,action={'resource':0,'count_index':0},forced=True,commands=interval['commands']))
            if not result['decision_ready']:continue
            before=env.frame;idle_mode=False
        if compact_idle and idle_mode:
            controls=timed('controls',env.policy_controls)
            if not any(a['ready'] for a in controls['abilities']) and not controls['reinforcement_ready']:
                observer.record_motion_frame(before,controls['revealed'])
                may_unlock=any(a['may_become_ready'] for a in controls['abilities']) or controls['donation_stock']>0
                ticks=min(8 if may_unlock else 240,scenario.get('max_steps',16000)-before['step'])
                if ticks<=0:raise RuntimeError('Native battle did not terminate within budget')
                batch=timed('advance',env.advance,ticks,[],endpoint_only=True);dt=env.frame['step']-before['step']
                steps[-1]['ticks']+=dt;previous+=dt;idle+=1;observer.record(batch['commands'])
                rejected+=sum(c['result']!=0 for c in batch['commands'])
                journal.append(dict(step=before['step'],ticks=dt,action={'resource':0,'count_index':0},forced=True,commands=batch['commands']))
                continue
            idle_mode=False
        native=timed('policy_state',env.policy_state);obs=timed('spatial_build',observer.build,before,native,previous_ticks=previous)
        forced=all(r['kind']=='wait' for r in obs['resources']) and bool(steps)
        if forced:
            action={'resource':0,'count_index':0};commands=[];idle+=1;idle_mode=True
        else:
            progress=timed('reward_progress',env.battle_outcome)
            action,lp,value,hidden=timed('model_act',model.act,obs,hidden,**({'greedy':True} if greedy else {}))
            kind=obs['resources'][action['resource']]['kind'];counts[kind]+=1
            commands=native_actions(obs,action)
        # Once every living hero has irreversibly used its ability and no
        # donated stock can unlock, only wait remains. No policy decision is
        # skipped; the same native ticks still execute.
        may_unlock=any(r.get('team')==0 and r['data']//1000000==28 and r.get('hp_raw',0)>0 and
            r.get('ability_may_become_ready',True) for r in native['entities']) or any(d['count']>0 for d in native.get('donations',[]))
        ticks=240 if forced and not may_unlock else 8
        if not forced and kind=='wait':ticks=obs['resources'][action['resource']].get('wait_ticks',8)
        ticks=min(ticks,scenario.get('max_steps',16000)-before['step'])
        if ticks<=0:raise RuntimeError('Native battle did not terminate within budget')
        batch=timed('advance',advance_policy_interval,env,ticks,commands,observer)
        bad=[c for c in batch['commands'] if c['result']!=0];rejected+=len(bad)
        journal.append(dict(step=before['step'],ticks=env.frame['step']-before['step'],
                            action=action,forced=forced,selected_wait_ticks=(obs['resources'][action['resource']].get('wait_ticks') if not forced and kind=='wait' else None),commands=batch['commands']))
        if not forced:
            observer.record(batch['commands'],dict(kind=kind,**action))
            steps.append(dict(observation=obs,action=action,log_prob=lp,value=value,
                ticks=env.frame['step']-before['step'],reward=0.,terminated=False,
                reward_progress=2*progress['stars']+progress['destruction']/100))
            previous=env.frame['step']-before['step']
        else:
            observer.record(batch['commands']);steps[-1]['ticks']+=env.frame['step']-before['step']
            previous+=env.frame['step']-before['step']
    outcome=timed('outcome',env.battle_outcome)
    reward=terminal_score(outcome,time_bonus=reward_mode!='terminal_no_time')
    assign_rewards(steps,outcome,reward_mode)
    steps[-1]['terminated']=True
    result=dict(version=version,layout_id=layout_id,label=label,greedy=greedy,score=reward,damage=outcome['destruction'],
        stars=outcome['stars'],remaining=outcome['remaining_native'],ticks=env.frame['step'],
        decisions=len(steps),rejected_commands=rejected,action_counts=counts,idle_intervals=idle,
        population=sum(r['count']*next(o['housing'] for o in profile['army'] if o['type_id']==r['type_id']) for r in plan['army']
                       if not next(o['siege'] for o in profile['army'] if o['type_id']==r['type_id'])),
        reward_mode=reward_mode,reward_sum=sum(s['reward'] for s in steps),
        reward_sum_error=sum(s['reward'] for s in steps)-reward,nonzero_rewards=sum(abs(s['reward'])>1e-10 for s in steps),
        wall_seconds=time.monotonic()-began,timings=timings,timing_calls=timing_calls,plan=plan,profile=profile,outcome=outcome,journal=journal)
    return result,steps
