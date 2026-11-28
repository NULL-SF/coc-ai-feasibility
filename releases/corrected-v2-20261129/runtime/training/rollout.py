"""Collect real complete native episodes with behaviour probabilities and journals."""
import time
from coc_battle import build_draft_context
from coc_battle.dataset import EpisodeWriter
from coc_battle.rewards import VERSION as REWARD_VERSION, score, interval_reward
from coc_battle.tensorizer import features, action_mask, command


def combat_episode(env, scenario, profile, plan, model, *, policy_version, journal_directory,
                   draft_version=0, greedy=False, label='combat'):
    began = time.monotonic()
    env.reset(scenario, attack_options=profile, army_plan=plan)
    context = env.draft_context()
    writer = EpisodeWriter(journal_directory, env,
                          policy_version=f'draft-{draft_version}/combat-{policy_version}')
    writer.manifest.update(reward_version=REWARD_VERSION, collection_phase=label,
                           combat_policy_version=policy_version, draft_policy_version=draft_version,
                           reset=env.reset_info, actor_features='public-building-pool-and-own-inventory-v1')
    hidden = None
    steps = []
    previous_ticks = 0
    forward_seconds = 0.
    advance_seconds = 0.
    rejected = 0
    initial_score = score(env.frame)
    while not env.frame['ended']:
        frame = env.frame
        mask = action_mask(frame)
        vector = features(context, env.initial_scenario, frame, previous_ticks=previous_ticks)
        start = time.monotonic()
        action, logp, value, hidden = model.act(vector, mask, hidden, greedy=greedy)
        forward_seconds += time.monotonic()-start
        native = command(action)
        # With no remaining deployable items the only action is wait. The
        # curriculum has no spells/abilities, so observe at 240 ticks there.
        ticks = 8 if any(mask[1:]) else 240
        ticks = min(ticks, scenario.get('max_steps', 16000)-frame['step'])
        if ticks <= 0:
            writer.finish(terminated=False, truncated=True, reason='training_budget')
            raise RuntimeError('Curriculum battle did not reach original termination')
        start = time.monotonic()
        batch = env.advance(ticks, [] if native is None else [native], episode_id=env.episode_id)
        advance_seconds += time.monotonic()-start
        actual_ticks = env.frame['step']-frame['step']
        reward = interval_reward(frame, env.frame)
        row = {'features': vector, 'mask': mask, 'action': action, 'log_prob': logp,
               'value': value, 'ticks': actual_ticks, 'reward': reward, 'terminated': env.frame['ended']}
        steps.append(row)
        rejected += sum(c['result'] != 0 for c in batch['commands'])
        writer.append(batch, decisions=[dict(row, phase='battle', native_action=native,
                                             policy_version=policy_version)])
        previous_ticks = actual_ticks
    writer.finish(terminated=True)
    final_score = score(env.frame)
    if abs(sum(s['reward'] for s in steps)-(final_score-initial_score)) > 1e-7:
        raise RuntimeError('Reward intervals do not sum to final native score')
    return {'policy_version': policy_version, 'steps': steps, 'bootstrap': 0.,
            'score': final_score, 'damage': env.frame['destruction'], 'terminated': True,
            'episode_id': env.episode_id, 'journal_directory': str(writer.path),
            'reset': env.reset_info.copy(), 'ticks': env.frame['step'], 'decisions': len(steps),
            'rejected_commands': rejected, 'forward_seconds': forward_seconds,
            'advance_seconds': advance_seconds, 'wall_seconds': time.monotonic()-began}
