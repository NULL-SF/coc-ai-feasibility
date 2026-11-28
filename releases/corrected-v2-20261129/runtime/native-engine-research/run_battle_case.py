"""Execute one original-engine scenario and persist every simulation frame."""
import argparse
import gzip
import hashlib
import json
import time
import traceback
from pathlib import Path
from battle_environment import BattleEnvironment
from engine_runtime import OUT


def execute_case(scenario, destination):
    report = {'scenario': scenario, 'completed_battle': False, 'error': None,
              'comparison_scope': 'every original subtick: native GameMode checksum + extracted state; no official reference',
              'frames': [], 'frame_hashes': [], 'commands': []}
    began = time.monotonic()
    try:
        env = BattleEnvironment(scenario)
        actions = {}
        for action in scenario['actions']:
            actions.setdefault(action['step'], []).append(action)
        report['initial_native_inventory'] = [{k: v for k, v in x.items() if k != 'pointer'} for x in env.inventory]
        for step in range(scenario.get('max_steps', 16000) + 1):
            frame = env.observe()
            report['frames'].append(frame)
            report['frame_hashes'].append(env.digest(frame))
            if frame['ended']:
                report['completed_battle'] = True
                break
            if step == scenario.get('max_steps', 16000):
                break
            for action in actions.get(step, []):
                env.queue(action)
            ended = env.step()
            if ended and not bool(env.runtime.uc.mem_read(env.runtime.read64(env.level + 0x40) + 0x1ba, 1)[0]):
                raise RuntimeError('Mode ended but battle log did not')
        report['commands'] = env.commands
        report['queued_count'] = len(env.queued)
        report['final_destruction'] = report['frames'][-1]['destruction']
        report['final_step'] = report['frames'][-1]['step']
        report['native_end'] = report['frames'][-1]['ended']
        report['trace_sha256'] = hashlib.sha256(''.join(report['frame_hashes']).encode()).hexdigest()
        report['events_tail'] = env.runtime.events[-8:]
    except Exception as exc:
        report['error'] = str(exc)
        report['traceback'] = traceback.format_exc()
    report['wall_seconds'] = time.monotonic() - began
    destination.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(destination, 'wt', encoding='utf-8') as stream:
        json.dump(report, stream, separators=(',', ':'))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scenario', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    result = execute_case(json.loads(args.scenario.read_text()), args.destination)
    print(json.dumps({k: v for k, v in result.items() if k not in ('frames', 'frame_hashes', 'traceback')}, ensure_ascii=False))
    if result['error']:
        print(result.get('traceback'))
        raise SystemExit(1)
