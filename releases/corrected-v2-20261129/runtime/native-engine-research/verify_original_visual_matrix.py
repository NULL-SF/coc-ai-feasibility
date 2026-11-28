"""Fresh original visual process per case; compare every logical state frame.

GPU captures are sampled, not compared to a full official client. This is an
explicit cross-component regression check, never an official pixel oracle.
"""
import argparse
import atexit
import gzip
import json
import time
import urllib.error
import urllib.request
from engine_runtime import OUT
from probe_first_battle import SCENARIO
from verify_original_battle_service import api, URL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', nargs='*')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--direct', action='store_true')
    args = parser.parse_args()
    cases = json.loads((OUT / 'matrix/manifest.json').read_text())['cases']
    if args.cases:
        cases = [c for c in cases if c['id'] in args.cases]
    request = api
    backend = None
    if args.direct:
        from serve_original_battle import Battle
        backend = Battle()
        atexit.register(backend.stop)
        def request(path, value=None):
            if path == 'create': return backend.create(value['scenario'])
            if path == 'advance': return backend.advance(value)
            if path == 'export': return backend.export()
            raise ValueError(path)
    directory = OUT / 'visual-matrix'
    directory.mkdir(exist_ok=True)
    summary = {'official_client_reference': False,
               'scope': 'fresh Android/Bionic original visual component versus original headless traces',
               'gpu_pixels_compared_to_official_client': False, 'cases': []}
    for case in cases:
        name = case['id']
        cached = directory / f'{name}.json'
        if args.resume and cached.exists():
            previous = json.loads(cached.read_text())
            if previous.get('all_frames_equal') and previous.get('error') is None:
                summary['cases'].append(previous)
                print('ALREADY VERIFIED', name, previous['frames_compared'], flush=True)
                continue
        print('START', name, flush=True)
        result = {'id': name, 'error': None}
        started = time.monotonic()
        try:
            reference = json.load(gzip.open(OUT / f'android-{name}-comparison.json.gz'))['frames']
            state = request('create', {'scenario': dict(case, layout=case.get('layout', SCENARIO))})
            result['pid'] = state['pid']
            captures = []
            def capture(label):
                path = directory / f'{name}-{label}.jpg'
                if backend:
                    path.write_bytes(backend.jpeg)
                else:
                    with urllib.request.urlopen(URL + '/api/frame.jpg') as response:
                        path.write_bytes(response.read())
                captures.append({'step': state['frame']['step'], 'file': path.name})
            capture('initial')
            midpoint = False
            while state['frame']['step'] < len(reference) - 1 and not state['frame']['ended']:
                step = state['frame']['step']
                count = min(120, len(reference) - 1 - step)
                actions = [dict(a, offset=a['step'] - step) for a in case['actions']
                           if step <= a['step'] < step + count]
                state = request('advance', {'steps': count, 'actions': actions})
                if any(a['kind'] == 'spell' for a in actions):
                    capture('spell-' + str(state['frame']['step']))
                if not midpoint and state['frame']['step'] >= len(reference) // 2:
                    capture('middle')
                    midpoint = True
            capture('final')
            actual = request('export')
            mismatches = [{'step': a['step'], 'fields': [k for k in a if a[k] != b.get(k)]}
                          for a, b in zip(actual['frames'], reference) if a != b]
            result.update(frames_compared=len(actual['frames']), expected_frames=len(reference),
                          all_frames_equal=actual['frames'] == reference, mismatches=mismatches[:10],
                          completed=state['frame']['ended'], destruction=state['frame']['destruction'],
                          captures=captures, commands=actual['commands'])
            with gzip.open(directory / f'{name}-frames.json.gz', 'wt') as stream:
                json.dump(actual, stream)
            if not result['all_frames_equal']:
                result['error'] = 'State frames differ from the headless reference'
        except urllib.error.HTTPError as exc:
            result['error'] = exc.read().decode()
        except Exception as exc:
            result['error'] = str(exc)
        result['elapsed_seconds'] = time.monotonic() - started
        (directory / f'{name}.json').write_text(json.dumps(result, indent=2))
        summary['cases'].append(result)
        summary['passing_cases'] = sum(c.get('all_frames_equal', False) and c['error'] is None for c in summary['cases'])
        summary['frames_compared'] = sum(c.get('frames_compared', 0) for c in summary['cases'])
        (directory / 'summary.json').write_text(json.dumps(summary, indent=2))
        print('RESULT', name, result.get('frames_compared'), result.get('all_frames_equal'),
              result['error'], round(result['elapsed_seconds'], 1), flush=True)
        if result['error']:
            raise RuntimeError(f'Visual case {name} failed: {result["error"]}')


if __name__ == '__main__':
    main()
