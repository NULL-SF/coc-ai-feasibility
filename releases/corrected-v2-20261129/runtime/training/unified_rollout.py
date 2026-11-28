"""Full unified draft -> original native attack -> terminal reward trajectory."""
import time
from coc_battle.unified_draft import UnifiedDraft
from coc_battle.unified_battle import UnifiedBattle
from .layout_rollout import terminal_score


def episode(env,scenario,profile,model,*,version=0,layout_id='fixture',greedy=False,generator=None):
    began=time.monotonic();draft=UnifiedDraft(scenario,profile);steps=[]
    def retained(o):return model.replay_observation(o) if hasattr(model,'replay_observation') else o
    # Every configuration action consumes a capacity, resource, slot or mode.
    limit=sum(draft.builder.profile['capacities'].values())+4*profile['capacities']['hero_slots']+2
    for _ in range(limit):
        o=draft.observation();a,lp,_,_=model.act(o,greedy=greedy,generator=generator)
        draft.apply(o,a);steps.append(dict(observation=retained(o),action=a,log_prob=lp,ticks=0,reward=0.))
        if draft.done:break
    if not draft.done:raise RuntimeError('Draft exceeded finite construction bound')
    plan=draft.plan()
    # Construct/import the original native runtime only after start_attack.
    env=env() if callable(env) else env
    battle=UnifiedBattle(env,scenario,profile,plan,tick_unit=scenario.get("unified_tick_unit",1));journal=[]
    while not env.frame['ended']:
        o=battle.observation();a,lp,_,_=model.act(o,greedy=greedy,generator=generator)
        result=battle.apply(o,a)
        if result['ticks']<1:raise RuntimeError('Battle decision returned zero-tick feedback')
        steps.append(dict(observation=retained(o),action=a,log_prob=lp,ticks=result['ticks'],reward=0.))
        journal.append(dict(step=o['context']['clock'],action=a,**result))
    outcome=env.battle_outcome();reward=terminal_score(outcome,time_bonus=False)
    steps[-1].update(reward=reward,terminated=True)
    return dict(version=version,layout_id=layout_id,steps=steps,score=reward,stars=outcome['stars'],damage=outcome['destruction'],
                outcome=outcome,plan=plan,journal=journal,rejected_commands=0,wall_seconds=time.monotonic()-began)
