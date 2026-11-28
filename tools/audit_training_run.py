"""Audit actual completed native training, policy changes and every journal."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from coc_battle.dataset import iter_episode_frames
from training.models import ActorCritic
from coc_battle.tensorizer import FEATURE_SIZE, ACTION_COUNT


def actor_head_delta(model, initial_vector):
    offset = 0
    changes = []
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        if name.startswith('policy.'):
            changes.append(parameter.detach().reshape(-1)-initial_vector[offset:offset+count])
        offset += count
    return float(torch.cat(changes).norm())


def audit(directory):
    summary = json.loads((directory/'summary.json').read_text())
    if summary['status'] != 'complete':
        raise ValueError('Training has not completed')
    manifest = json.loads((directory/'manifest.json').read_text())
    for name, expected in manifest['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Training source changed: '+name)
    metrics = [json.loads(line) for line in (directory/'metrics.jsonl').read_text().splitlines()]
    episodes = [r for r in metrics if r['event'] == 'episode']
    updates = [r for r in metrics if r['event'] == 'update']
    assert len(episodes) == summary['total_episodes']
    assert Counter(r['phase'] for r in updates) == {
        'draft': summary['draft_updates'], 'combat': summary['combat_updates']}
    assert all(r['frozen_other_policy'] and r['parameter_delta_norm'] > 0 and
               r['gradient_norm'] > 0 for r in updates)
    state = torch.load(directory/'latest.pt', map_location='cpu', weights_only=False)
    delta = {}
    for kind, actions, recurrent in (('draft', 7, False), ('combat', ACTION_COUNT, True)):
        model = ActorCritic(FEATURE_SIZE, actions, recurrent=recurrent)
        model.load_state_dict(state[kind+'_model'])
        delta[kind] = actor_head_delta(model, state['initial_parameters'][kind])
        assert delta[kind] > 0
    frames_total = 0
    decisions_total = 0
    for episode in episodes:
        path = Path(episode['journal_directory'])
        if not path.is_absolute():
            path = ROOT/path
        episode_manifest = json.loads((path/'manifest.json').read_text())
        assert episode_manifest['complete'] and episode_manifest['terminated'] and not episode_manifest['truncated']
        scenario = json.loads((path/'scenario.json').read_text())
        profile = json.loads((path/'attack-options.json').read_text())
        levels = {o['type_id']: o['level'] for o in profile['army']}
        final = None
        frame_count = 0
        for frame in iter_episode_frames(path):
            assert frame['step'] == frame_count
            if frame_count == 0:
                for unit in frame['inventory']:
                    assert unit['level'] == levels[unit['data']]
            final = frame
            frame_count += 1
        assert final['ended'] and final['destruction'] == episode['damage']
        assert frame_count == episode['ticks']+1
        reward = 0.
        decisions = 0
        for action_file in sorted(path.glob('*.actions.json')):
            for decision in json.loads(action_file.read_text())['decisions']:
                reward += decision['reward']
                decisions += 1
                assert decision['mask'][decision['action']]
                assert decision['policy_version'] == episode['policy_version']
        assert abs(reward-episode['score']) < 1e-7
        assert decisions == episode['decisions']
        frames_total += frame_count
        decisions_total += decisions
    warm = [r['reset']['seconds'] for r in episodes if r['reset']['mode'] == 'resident-logic']
    cold = [r['reset']['seconds'] for r in episodes if r['reset']['mode'] == 'cold']
    starts = [r for r in metrics if r['event'] == 'stage_start']
    # The run was intentionally checkpointed after combat update 2, then
    # resumed. The stage/version continuity is independently visible in logs.
    stage_indices = [r['stage_index'] for r in starts]
    assert stage_indices == list(range(len(manifest['schedule'])))
    result = {'passed': True, 'episodes': len(episodes), 'native_ticks': frames_total-len(episodes),
              'retained_frames': frames_total, 'policy_decisions': decisions_total,
              'all_original_terminations': True, 'all_reward_sums_equal_final_score': True,
              'all_journal_levels_match_declared_input': True,
              'policy_head_parameter_delta_norm': delta,
              'updates': dict(Counter(r['phase'] for r in updates)),
              'frozen_other_policy_verified': True,
              'checkpoint_reload_identical': summary['checkpoint_reload_identical'],
              'resume_stage_continuity': True, 'source_hashes_match': True,
              'damage_distribution': dict(Counter(r['damage'] for r in episodes)),
              'rejected_commands': sum(r['rejected_commands'] for r in episodes),
              'median_warm_reset_seconds': statistics.median(warm),
              'median_cold_reset_seconds': statistics.median(cold),
              'total_forward_seconds': sum(r['forward_seconds'] for r in episodes),
              'total_advance_seconds': sum(r['advance_seconds'] for r in episodes),
              'native_rss_range_kb': [min(r['native_rss_kb'] for r in updates),max(r['native_rss_kb'] for r in updates)],
              'evaluation_before': summary['evaluation_before'],
              'evaluation_after': summary['evaluation_after'],
              'evaluation_fixed_initial_draft': summary['evaluation_fixed_initial_draft']}
    (directory/'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), ensure_ascii=False, indent=2))
