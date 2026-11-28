"""Run small, real native-engine training through draft and combat PPO phases."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time
import traceback

import torch
from coc_battle.compute import resolve_model_device

from coc_battle import HeadlessBattle, build_draft_context
from coc_battle.tensorizer import FEATURE_SIZE, ACTION_COUNT, features
from coc_battle.rewards import VERSION as REWARD_VERSION
from .models import ActorCritic, parameter_vector
from .learner import PPOLearner
from .curriculum import make_task, army_from_choice
from .rollout import combat_episode

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_SCHEMA = 'coc-training-checkpoint-v1'


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def episode_summary(episode):
    return {k: v for k, v in episode.items() if k not in ('steps', 'bootstrap')}


def task_for(index, config, *, evaluation=False):
    if evaluation:
        return make_task(orientation=index % 4, budget=config['budget'], level=1,
                         shifted=index % 4 >= 2)
    # Two ordinary orientations, with actual levels sampled as a whole task.
    return make_task(orientation=index % 2, budget=config['budget'], level=1+(index//2)%2)


def rss_kb(env):
    if env.backend=='gpu':
        # The original bootstrap process has already exited. Report resident
        # host memory of this GPU worker, rather than an absent Android PID.
        text=Path('/proc/self/status').read_text()
        return int(next(line for line in text.splitlines() if line.startswith('VmRSS:')).split()[1])
    text = subprocess.check_output(env.adb+['shell', 'cat', f'/proc/{env.pid}/status'], text=True)
    return int(next(line for line in text.splitlines() if line.startswith('VmRSS:')).split()[1])


def train(config, output, *, resume=None, stop_after_updates=None, device='auto'):
    device = resolve_model_device(device)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    draft_model = ActorCritic(FEATURE_SIZE, 7).to(device)
    combat_model = ActorCritic(FEATURE_SIZE, ACTION_COUNT, recurrent=True).to(device)
    draft = PPOLearner(draft_model, learning_rate=config['learning_rate'], epochs=config['ppo_epochs'])
    combat = PPOLearner(combat_model, learning_rate=config['learning_rate'], epochs=config['ppo_epochs'])
    initial_draft = deepcopy(draft_model)
    cursor = 0
    initial_evaluation = None
    total_episodes = 0
    initial_parameters = {'draft': parameter_vector(draft_model), 'combat': parameter_vector(combat_model)}
    schedule = ['combat']*config['warmup_updates']+['draft']*config['draft_updates']
    schedule += [kind for _ in range(config['alternating_cycles']) for kind in ('combat', 'draft')]
    if resume:
        # This is a checkpoint produced by this local runner, including
        # optimizer and RNG state, rather than a third-party model payload.
        state = torch.load(resume, map_location='cpu', weights_only=False)
        if state['schema_version'] != CHECKPOINT_SCHEMA or state['config'] != config:
            raise ValueError('Checkpoint schema or training config mismatch')
        draft_model.load_state_dict(state['draft_model'])
        combat_model.load_state_dict(state['combat_model'])
        initial_draft.load_state_dict(state['initial_draft_model'])
        draft.optimizer.load_state_dict(state['draft_optimizer'])
        combat.optimizer.load_state_dict(state['combat_optimizer'])
        draft.version, combat.version = state['draft_version'], state['combat_version']
        cursor, total_episodes = state['schedule_cursor'], state['total_episodes']
        initial_evaluation = state['initial_evaluation']
        initial_parameters = state['initial_parameters']
        torch.set_rng_state(state['torch_rng'])
        random.setstate(state['python_rng'])
        if device.type == 'cuda' and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    write_json(output/'config.json', config)
    sources = list((ROOT/'training').glob('*.py'))+list((ROOT/'coc_battle').glob('*.py'))
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    manifest = {'schema_version': 'coc-training-run-v1', 'reward_version': REWARD_VERSION,
        'engine_version': '18.647.5', 'torch_version': torch.__version__, 'device': str(device),
        'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'feature_size': FEATURE_SIZE, 'draft_action_count': 7, 'combat_action_count': ACTION_COUNT,
        'curriculum': 'two troop types, seven count ratios, four edge sites, no spells/heroes',
        'native_rng_seed_control': False, 'policy_and_sampler_seed': config['seed'],
        'source_sha256': source_hashes, 'schedule': schedule, 'resumed_from': str(resume) if resume else None}
    write_json(output/'manifest.json', manifest)
    began = time.monotonic()
    metrics_file = (output/'metrics.jsonl').open('a', buffering=1)

    def event(kind, **value):
        record = dict(event=kind, elapsed_seconds=time.monotonic()-began, **value)
        line = json.dumps(record, ensure_ascii=False)
        metrics_file.write(line+'\n')
        print(line, flush=True)

    def save(next_cursor):
        state = {'schema_version': CHECKPOINT_SCHEMA, 'config': config,
                 'draft_model': draft_model.state_dict(), 'combat_model': combat_model.state_dict(),
                 'draft_optimizer': draft.optimizer.state_dict(), 'combat_optimizer': combat.optimizer.state_dict(),
                 'draft_version': draft.version, 'combat_version': combat.version,
                 'initial_draft_model': initial_draft.state_dict(), 'initial_parameters': initial_parameters,
                 'schedule_cursor': next_cursor, 'total_episodes': total_episodes,
                 'initial_evaluation': initial_evaluation, 'torch_rng': torch.get_rng_state(),
                 'python_rng': random.getstate(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                 'manifest': manifest}
        temporary = output/'latest.pt.tmp'
        torch.save(state, temporary)
        temporary.replace(output/'latest.pt')

    def sample(env, scenario, profile, choice, *, greedy=False, label='combat'):
        nonlocal total_episodes
        episode = combat_episode(env, scenario, profile, army_from_choice(choice, profile),
            combat_model, policy_version=combat.version, draft_version=draft.version,
            journal_directory=output/'episodes', greedy=greedy, label=label)
        total_episodes += 1
        event('episode', phase=label, composition_choice=choice, **episode_summary(episode))
        return episode

    def evaluate(env, model, label):
        results = []
        for index in range(config['evaluation_episodes']):
            scenario, profile = task_for(index, config, evaluation=True)
            context = build_draft_context(scenario, profile)
            choice, _, _, _ = model.act(features(context), [True]*7, greedy=True)
            episode = sample(env, scenario, profile, choice, greedy=True, label=label)
            results.append(dict(context_index=index, composition_choice=choice, **episode_summary(episode)))
        result = {'mean_score': sum(r['score'] for r in results)/len(results),
                  'mean_damage': sum(r['damage'] for r in results)/len(results), 'episodes': results}
        event('evaluation', phase=label, mean_score=result['mean_score'], mean_damage=result['mean_damage'])
        return result

    try:
        with HeadlessBattle(device=device, reuse_runtime=True, max_resident_episodes=config['max_resident_episodes']) as env:
            if initial_evaluation is None:
                initial_evaluation = evaluate(env, draft_model, 'evaluation-before')
                write_json(output/'evaluation-before.json', initial_evaluation)
                save(cursor)
            completed_this_run = 0
            for stage_index in range(cursor, len(schedule)):
                phase = schedule[stage_index]
                trajectories = []
                frozen_model = combat_model if phase == 'draft' else draft_model
                frozen = parameter_vector(frozen_model)
                event('stage_start', phase=phase, stage_index=stage_index,
                      draft_version=draft.version, combat_version=combat.version)
                for index in range(config['episodes_per_update']):
                    scenario, profile = task_for(stage_index*config['episodes_per_update']+index, config)
                    context = build_draft_context(scenario, profile)
                    vector = features(context)
                    if phase == 'combat':
                        if stage_index < config['warmup_updates'] or random.random()<.25:
                            choice = random.randrange(7)
                        else:
                            choice, _, _, _ = draft_model.act(vector, [True]*7)
                        trajectories.append(sample(env, scenario, profile, choice, label='combat-train'))
                    else:
                        choice, logp, value, _ = draft_model.act(vector, [True]*7)
                        scores = [sample(env, scenario, profile, choice, label='draft-train')['score']
                                  for _ in range(config['draft_repeats'])]
                        reward = sum(scores)/len(scores)
                        transition = {'features': vector, 'mask': [True]*7, 'action': choice,
                                      'log_prob': logp, 'value': value, 'ticks': 1,
                                      'reward': reward, 'terminated': True}
                        trajectories.append({'policy_version': draft.version, 'steps': [transition]})
                        with (output/'draft-transitions.jsonl').open('a') as stream:
                            stream.write(json.dumps({'draft_version': draft.version, 'combat_version': combat.version,
                                'transition': transition, 'repeat_scores': scores, 'context': context})+'\n')
                learner = draft if phase == 'draft' else combat
                update = learner.update(trajectories)
                if not torch.equal(frozen, parameter_vector(frozen_model)):
                    raise RuntimeError('Updating one policy changed the supposedly frozen executor')
                if update['parameter_delta_norm'] <= 0:
                    raise RuntimeError('PPO optimizer did not change model parameters')
                event('update', phase=phase, stage_index=stage_index, frozen_other_policy=True,
                      native_rss_kb=rss_kb(env), **update)
                save(stage_index+1)
                completed_this_run += 1
                if stop_after_updates is not None and completed_this_run >= stop_after_updates:
                    result = {'status': 'checkpointed', 'schedule_cursor': stage_index+1,
                              'draft_version': draft.version, 'combat_version': combat.version,
                              'total_episodes': total_episodes}
                    write_json(output/'summary.json', result)
                    return result
            final_evaluation = evaluate(env, draft_model, 'evaluation-after')
            fixed_draft_evaluation = evaluate(env, initial_draft, 'evaluation-fixed-initial-draft')
            write_json(output/'evaluation-after.json', final_evaluation)
            write_json(output/'evaluation-fixed-initial-draft.json', fixed_draft_evaluation)
            save(len(schedule))
        delta_draft = float((parameter_vector(draft_model)-initial_parameters['draft']).norm())
        delta_combat = float((parameter_vector(combat_model)-initial_parameters['combat']).norm())
        # A serialized policy must reproduce the exact inference tensors.
        checkpoint = torch.load(output/'latest.pt', map_location='cpu', weights_only=False)
        loaded = ActorCritic(FEATURE_SIZE, ACTION_COUNT, recurrent=True).to(device)
        loaded.load_state_dict(checkpoint['combat_model'])
        test = torch.zeros(1, 3, FEATURE_SIZE, device=device)
        with torch.no_grad():
            assert torch.equal(loaded(test)[0], combat_model(test)[0])
        result = {'status': 'complete', 'passed': True, 'total_episodes': total_episodes,
            'draft_updates': draft.version, 'combat_updates': combat.version,
            'draft_parameter_delta_norm': delta_draft, 'combat_parameter_delta_norm': delta_combat,
            'evaluation_before': initial_evaluation['mean_damage'],
            'evaluation_after': final_evaluation['mean_damage'],
            'evaluation_fixed_initial_draft': fixed_draft_evaluation['mean_damage'],
            'checkpoint_reload_identical': True, 'reward_version': REWARD_VERSION,
            'end_to_end_wall_seconds_this_invocation': time.monotonic()-began,
            'scope': manifest['curriculum']}
        if draft.version == 0 or combat.version == 0 or delta_draft <= 0 or delta_combat <= 0:
            raise RuntimeError('Both policy stages must actually train')
        write_json(output/'summary.json', result)
        event('complete', **result)
        return result
    except BaseException:
        write_json(output/'failure.json', {'traceback': traceback.format_exc(), 'total_episodes': total_episodes})
        raise
    finally:
        metrics_file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--architecture', choices=('spatial','legacy'), default='spatial')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--device', default='auto', help='auto: prefer CUDA with CPU fallback; or select cuda:N / cpu')
    parser.add_argument('--stop-after-updates', type=int)
    args = parser.parse_args()
    config_path = args.config or ROOT/('configs/shared_training.json' if args.architecture == 'spatial' else 'configs/training_smoke.json')
    config = json.loads(config_path.read_text())
    runner = train
    if args.architecture == 'spatial':
        from .shared_run import train as runner
    print(json.dumps(runner(config, args.output, resume=args.resume,
                           stop_after_updates=args.stop_after_updates, device=args.device), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
